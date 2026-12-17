"""Learning curve: does performance still improve with more training subjects?

Same subject-grouped CV as run_experiment.py. Within every outer fold, the TRAINING subjects
are subsampled (stratified by label, all sessions of a kept subject stay) to a fraction of the
fold; the TEST fold is always complete, so every point is scored on the same held-out data.
--extra-train FILE: sessions listed there (e.g. the over-18 list) are never tested and are added
in full to every training fold; the fraction applies to the other sessions only. Subjects that
also have a session outside the file are dropped from the extra set, so no subject is on both sides.

    python scripts/learning_curve.py --dataset abide --atlas schaefer100 --gsr \
        --features tangent+confounds --fractions 0.1 0.2 0.4 0.6 0.8 1.0 --jobs 24
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abidefc import run_metadata  # noqa: E402
from abidefc.evaluation import _fold, metrics  # noqa: E402
from abidefc.ingestion_abide import load_abide, load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402


def subsample_subjects(train, y, groups, frac, rng):
    if frac >= 1:
        return train
    subj = np.unique(groups[train])
    lab = np.array([np.bincount(y[train][groups[train] == s]).argmax() for s in subj])
    keep = []
    for c in np.unique(lab):
        sc = subj[lab == c]
        keep.extend(rng.choice(sc, max(2, int(round(frac * len(sc)))), replace=False))
    return train[np.isin(groups[train], keep)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["abide"], default="abide", help="kept for run-id compatibility")
    ap.add_argument("--abide-dir", nargs="+", default=["/data/datasets/vmiguel/abide_ts_v2"])
    ap.add_argument("--abide-participants", nargs="+", default=[str(Path.home() / "Desktop/ABIDE/participants.tsv")])
    ap.add_argument("--cohorts", nargs="+", default=None, help="names for several --abide-dir; pools them")
    ap.add_argument("--exclude-sessions", type=Path, default=None, help="sessions to drop entirely")
    ap.add_argument("--extra-train", type=Path, default=None, help="sessions always in training, never tested")
    ap.add_argument("--tag", default="")
    ap.add_argument("--task", default="asd_vs_tdc")
    ap.add_argument("--atlas", default=None)
    ap.add_argument("--gsr", action="store_true")
    ap.add_argument("--features", default="tangent+confounds")
    ap.add_argument("--model", default="logreg")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads-per-job", type=int, default=None)
    a = ap.parse_args()

    task = TASKS[a.task]
    if a.cohorts:
        ds = load_abide_cohorts([Path(d) for d in a.abide_dir], [Path(p) for p in a.abide_participants], a.cohorts,
                                variant="bp", atlas=a.atlas, gsr=a.gsr)
    else:
        ds = load_abide(a.abide_dir[0], a.abide_participants[0], "bp", atlas=a.atlas, gsr=a.gsr)
    idx, y = select(ds.manifest, task)
    ses = ds.manifest["session"].iloc[idx].to_numpy()
    if a.exclude_sessions:
        keep = ~np.isin(ses, a.exclude_sessions.read_text().split())
        idx, y, ses = idx[keep], y[keep], ses[keep]
    meta = ds.manifest.iloc[idx].reset_index(drop=True)
    series = [ds.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()
    tr = float(meta["json_TR"].median())
    extra = np.isin(ses, a.extra_train.read_text().split()) if a.extra_train else np.zeros(len(y), bool)
    extra &= ~np.isin(groups, groups[~extra])
    main_i, extra_i = np.flatnonzero(~extra), np.flatnonzero(extra)
    print(f"{len(main_i)} evaluated sessions, {len(extra_i)} extra training sessions", flush=True)

    tasks = []
    for r in range(a.repeats):
        seed = a.seed + r
        sp = StratifiedGroupKFold(n_splits=a.splits, shuffle=True, random_state=seed)
        for f_i, (train, test) in enumerate(sp.split(np.zeros(len(main_i)), y[main_i], groups[main_i])):
            train, test = main_i[train], main_i[test]
            for frac in a.fractions:
                rng = np.random.default_rng([seed, f_i, int(frac * 1000)])
                tasks.append((r, frac, np.r_[subsample_subjects(train, y, groups, frac, rng), extra_i], test, seed))
    print(f"{len(tasks)} fits ({len(a.fractions)} fractions x {a.repeats} repeats x {a.splits} folds)", flush=True)

    from joblib import Parallel, delayed
    done = Parallel(n_jobs=a.jobs, backend="loky", verbose=5)(
        delayed(_fold)(series, meta, y, groups, tr_, te, a.features, a.model, s, tr, a.threads_per_job)
        for _, _, tr_, te, s in tasks)

    proba = {(r, f): np.full((len(y), len(task.classes)), np.nan) for r in range(a.repeats) for f in a.fractions}
    n_train = {f: [] for f in a.fractions}
    for (r, f, tr_, _, _), (test, p) in zip(tasks, done):
        proba[(r, f)][test] = p
        n_train[f].append(len(np.unique(groups[np.setdiff1d(tr_, extra_i)])))
    key = "auc" if task.binary else "auc_macro_ovr"
    curve = []
    for f in a.fractions:
        vals = [metrics(y[main_i], proba[(r, f)][main_i], task.classes)[key] for r in range(a.repeats)]
        curve.append({"fraction": f, "train_subjects_mean": float(np.mean(n_train[f])),
                      key + "_mean": float(np.mean(vals)), key + "_sd": float(np.std(vals))})
        print(f"  frac {f:.2f}  ~{np.mean(n_train[f]):.0f} train subjects  {key} {np.mean(vals):.3f} ± {np.std(vals):.3f}",
              flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = "_".join(filter(None, [stamp, "learningcurve", a.dataset, "+".join(a.cohorts or []), a.atlas or "",
                                    "gsr" if a.gsr else "", a.task, a.features.replace("+", "-"), a.model,
                                    "extra-" + a.extra_train.stem if a.extra_train else "", a.tag]))
    out = ROOT / "reports/learning_curves" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "curve.json").write_text(json.dumps({"task": task.name, "features": a.features, "evaluated_sessions": len(main_i),
                                                "extra_train_sessions": len(extra_i), "curve": curve}, indent=2))
    (out / "run_metadata.json").write_text(json.dumps(run_metadata.collect(
        run_id=run_id, data_package=ds.package_name, ts_variant="bp", task=task.name, features=a.features,
        model=a.model, cv={"splits": a.splits, "repeats": a.repeats, "seed": a.seed},
        exclude_motion_sensitivity=False), indent=2))
    print("->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
