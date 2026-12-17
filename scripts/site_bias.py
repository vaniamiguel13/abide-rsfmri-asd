"""Site-shortcut diagnostic (after Bissoto, Barata et al., "Even small correlation and diversity shifts pose
dataset-bias issues", Pattern Recognit Lett 2024, doi 10.1016/j.patrec.2024.01.026), for the under-18 reference.

Within every outer split, the TRAINING subjects are subsampled to the same size N under four conditions, so
only the composition changes:
  natural    random subjects (keeps the site-diagnosis association of ABIDE)
  balanced   ASD = TDC inside every site (site carries no information on diagnosis)
  amplified  inside every site the minority class is cut to half its natural share (site -> diagnosis stronger)
  fewsites   random subjects from a random half of the training sites (less site diversity, same N)
N = the size reachable by 'balanced' in that split. Outer splits: subject-grouped CV (test sites also seen in
training, where a site shortcut can help) and leave-one-site-out (unseen sites, where it cannot). The test set
is always complete. Reported: pooled AUC (CV, LSO), mean per-site AUC (LSO) and Cramer's V of site x diagnosis
in the training subjects. Aggregates only.
Usage: python scripts/site_bias.py --repeats 2 --jobs 3"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abidefc.evaluation import _fold  # noqa: E402
from abidefc.ingestion_abide import load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

CONDS = ["natural", "balanced", "amplified", "fewsites"]


def cramers_v(site, y):
    t = pd.crosstab(site, y).to_numpy().astype(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    chi2 = ((t - e) ** 2 / np.where(e > 0, e, 1)).sum()
    return float(np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))) if min(t.shape) > 1 else 0.0


def subsets(subj, ys, ss, rng):
    """Training subject sets for every condition, all of the same size N. subj/ys/ss: per-subject arrays."""
    out, bal = {}, []
    for s in np.unique(ss):
        a, t = subj[(ss == s) & (ys == 1)], subj[(ss == s) & (ys == 0)]
        k = min(len(a), len(t))
        bal += list(rng.choice(a, k, replace=False)) + list(rng.choice(t, k, replace=False))
    N = len(bal)
    out["balanced"] = np.array(bal)
    out["natural"] = rng.choice(subj, N, replace=False)
    amp = []
    for s in np.unique(ss):
        a, t = subj[(ss == s) & (ys == 1)], subj[(ss == s) & (ys == 0)]
        lo, hi = (a, t) if len(a) < len(t) else (t, a)
        amp += list(hi) + list(rng.choice(lo, len(lo) // 2, replace=False)) if len(lo) else list(hi)
    out["amplified"] = rng.choice(np.array(amp), min(N, len(amp)), replace=False)
    us = rng.permutation(np.unique(ss))
    half = subj[np.isin(ss, us[: max(1, len(us) // 2)])]
    k = 1
    while len(half) < N and k < len(us):  # grow the site set until N subjects are available
        half = subj[np.isin(ss, us[: len(us) // 2 + k])]
        k += 1
    out["fewsites"] = rng.choice(half, min(N, len(half)), replace=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads-per-job", type=int, default=3)
    a = ap.parse_args()
    D = ["/data/datasets/vmiguel/abide_ts_v2", "/data/datasets/vmiguel/abide2_ts_v2"]
    P = [str(Path.home() / "Desktop/ABIDE/participants.tsv"), "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"]
    ds = load_abide_cohorts([Path(d) for d in D], [Path(p) for p in P], ["ABIDE-I", "ABIDE-II"], variant="bp",
                            atlas="schaefer200tian32")
    task = TASKS["asd_vs_tdc"]
    idx, y = select(ds.manifest, task)
    drop = set(Path("/data/datasets/vmiguel/regqc_lists/over18.txt").read_text().split())
    keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy()
    idx, y = idx[keep], y[keep]
    meta = ds.manifest.iloc[idx].reset_index(drop=True)
    series = [ds.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()
    site = meta["scanner_manufacturer"].to_numpy()
    tr = float(meta["json_TR"].median())
    subj = pd.Series(np.arange(len(y))).groupby(groups).first()
    S_id, S_y, S_s = subj.index.to_numpy(), y[subj.to_numpy()], site[subj.to_numpy()]
    print(f"{len(y)} sessions, {len(S_id)} subjects, {len(np.unique(site))} sites; Cramer's V site x dx (all) "
          f"{cramers_v(S_s, S_y):.3f}", flush=True)

    tasks = []  # (protocol, repeat, condition, train idx, test idx, seed, V)
    for r in range(a.repeats):
        sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
        splits = [("CV", tr_, te) for tr_, te in sp.split(np.zeros(len(y)), y, groups)]
        splits += [("LSO", np.flatnonzero(site != s), np.flatnonzero(site == s))
                   for s in np.unique(site) if len(np.unique(y[site == s])) == 2]
        for k, (proto, tr_, te) in enumerate(splits):
            m = np.isin(S_id, groups[tr_])
            rng = np.random.default_rng([r, k])
            for cond, sub in subsets(S_id[m], S_y[m], S_s[m], rng).items():
                tri = tr_[np.isin(groups[tr_], sub)]
                V = cramers_v(S_s[np.isin(S_id, sub)], S_y[np.isin(S_id, sub)])
                tasks.append((proto, r, cond, tri, te, r, V, len(sub)))
    print(f"{len(tasks)} fits", flush=True)
    from joblib import Parallel, delayed
    done = Parallel(n_jobs=a.jobs, backend="loky", verbose=2)(
        delayed(_fold)(series, meta, y, groups, t[3], t[4], "tangent+confounds", "logreg", t[5], tr, a.threads_per_job)
        for t in tasks)
    rows = []
    for proto in ("CV", "LSO"):
        for cond in CONDS:
            for r in range(a.repeats):
                sel = [(t, d) for t, d in zip(tasks, done) if t[0] == proto and t[1] == r and t[2] == cond]
                p = np.full(len(y), np.nan)
                per = []
                for t, (test, pr) in sel:
                    p[test] = pr[:, 1]
                    if proto == "LSO":
                        per.append(roc_auc_score(y[test], pr[:, 1]))
                ok = ~np.isnan(p)
                rows.append(dict(protocol=proto, condition=cond, repeat=r, auc=roc_auc_score(y[ok], p[ok]),
                                 per_site=np.mean(per) if per else np.nan,
                                 V=np.mean([t[6] for t, _ in sel]), N=np.mean([t[7] for t, _ in sel])))
    df = pd.DataFrame(rows).groupby(["protocol", "condition"], sort=False).agg(
        auc=("auc", "mean"), auc_sd=("auc", "std"), per_site=("per_site", "mean"), V=("V", "mean"), N=("N", "mean"))
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
