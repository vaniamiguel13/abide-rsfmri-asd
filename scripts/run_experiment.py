"""Run one validation experiment and write traceable evidence.

Example:
    python scripts/run_experiment.py --dataset abide --abide-dir DIR_I DIR_II --abide-participants TSV_I TSV_II \
        --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --features tangent+confounds --model logreg

Writes:
    reports/runs/<run_id>/metrics.json        aggregate metrics only (safe to commit)
    reports/runs/<run_id>/run_metadata.json   commit, data package, versions, command
    data/derived/runs/<run_id>/predictions.csv  per-session predictions with ABIDE IDs (git-ignored)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abidefc import evaluation, run_metadata  # noqa: E402
from abidefc.ingestion_abide import load_abide, load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["abide"], default="abide", help="kept for run-id compatibility")
    ap.add_argument("--abide-dir", type=Path, nargs="+", help="folder(s) with per_scan/*.npz from abide_extract_ts.py")
    ap.add_argument("--abide-participants", type=Path, nargs="+", help="participants.tsv, one per --abide-dir")
    ap.add_argument("--cohorts", nargs="+", default=None,
                    help="names for several --abide-dir (e.g. ABIDE-I ABIDE-II); pools them")
    ap.add_argument("--external-test", default=None,
                    help="cohort name: train on all other cohorts, test once on this one (no CV)")
    ap.add_argument("--pseudo-label", type=float, default=0.0,
                    help="with --external-test: self-training round, this fraction per side per test site")
    ap.add_argument("--atlas", default=None,
                    help="atlas key stored in multi-atlas extractions (e.g. schaefer200tian32, basc122)")
    ap.add_argument("--gsr", action="store_true", help="regress the global signal at load time")
    ap.add_argument("--qc-atlas-only", action="store_true",
                    help="ABIDE: empty-ROI QC on the analysed atlas only (not every stored atlas)")
    ap.add_argument("--concat-runs", action="store_true",
                    help="ABIDE: join the runs of each subject (same TR) into one series")
    ap.add_argument("--csf", action="store_true", help="use series with the ventricular CSF signal regressed")
    ap.add_argument("--csf-fold-rois", type=Path, default=None,
                    help="pre-computed training-mask CSF ROIs (scripts/csf_fold_rois.py), for 'csfx:' features")
    ap.add_argument("--exclude-sessions", type=Path, default=None,
                    help="text file with one manifest 'session' per line to drop (e.g. extra QC exclusions)")
    ap.add_argument("--variant", choices=["bp", "nobp"], default="bp",
                    help="band-passed 0.01-0.1 Hz (default) or unfiltered time series")
    ap.add_argument("--task", choices=sorted(TASKS), default="asd_vs_tdc")
    ap.add_argument("--features", default="fc+confounds",
                    help="'+'-joined blocks: fc, leidaK (e.g. leida5), confounds")
    ap.add_argument("--model", choices=["logreg", "rf", "mlp", "svm", "lowrank", "lowrank4", "proto", "signlr", "enet", "enetgrid", "pcaenet", "logregsite", "logregsw", "bnt", "bntvrex", "bnt2", "bnt2vrex", "logregvrex1", "logregvrex10", "logregvrex100", "logreglw", "milattn", "milmean"], default="logreg")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--permutations", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1, help="parallel CV folds (processes)")
    ap.add_argument("--threads-per-job", type=int, default=None,
                    help="BLAS/OpenMP threads per process (set when --jobs > 1)")
    ap.add_argument("--exclude-motion-sensitivity", action="store_true",
                    help="drop the 14 sessions with mean FD (Power) > 0.5 mm")
    ap.add_argument("--leave-scanner-out", action="store_true")
    ap.add_argument("--tag", default="", help="free-text label added to the run id")
    args = ap.parse_args()

    task = TASKS[args.task]
    if args.cohorts:
        ds = load_abide_cohorts(args.abide_dir, args.abide_participants, args.cohorts, variant=args.variant,
                                atlas=args.atlas, gsr=args.gsr, csf=args.csf,
                                qc_atlas_only=args.qc_atlas_only, concat_runs=args.concat_runs)
        print("  abide QC:", ds.qc_counts)
    else:
        ds = load_abide(args.abide_dir[0], args.abide_participants[0], args.variant, atlas=args.atlas, gsr=args.gsr, csf=args.csf,
                        ventricles="vent" in args.features, csf_fold_rois=args.csf_fold_rois,
                        qc_atlas_only=args.qc_atlas_only, concat_runs=args.concat_runs)
        print("  abide QC:", ds.qc_counts)
    idx, y = select(ds.manifest, task)
    if args.exclude_sessions:
        drop = set(args.exclude_sessions.read_text().split())
        keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy()
        print(f"  excluding {int((~keep).sum())} sessions listed in {args.exclude_sessions.name}")
        idx, y = idx[keep], y[keep]
    if args.exclude_motion_sensitivity:
        keep = ~ds.manifest["motion_sensitivity_exclude"].iloc[idx].to_numpy()
        idx, y = idx[keep], y[keep]
    tr = float(ds.manifest["json_TR"].median())   # used only for LEiDA dwell times

    sub = ds.manifest.iloc[idx]
    counts = {
        "sessions": {task.classes[k]: v for k, v in sorted(Counter(y).items())},
        "subjects": sub.groupby(task.column)["subject_id"].nunique().to_dict(),
        "scanner_by_class": sub.groupby([task.column, "scanner_manufacturer"]).size().unstack(fill_value=0).to_dict(),
    }
    if "cohort" in sub.columns:
        counts["cohort_by_class"] = sub.groupby([task.column, "cohort"]).size().unstack(fill_value=0).to_dict()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = "_".join(filter(None, [stamp, args.dataset, "+".join(args.cohorts) if args.cohorts else "", f"ext-{args.external_test}" if args.external_test else "", args.atlas or "", "csfreg" if args.csf else "", "gsr" if args.gsr else "", args.exclude_sessions.stem if args.exclude_sessions else "", args.task, args.features.replace("+", "-"), args.model,
                                     args.variant, "lowmotion" if args.exclude_motion_sensitivity else "", args.tag]))
    print(f"{run_id}\n  {task.description}\n  sessions {counts['sessions']}, subjects {counts['subjects']}")

    if args.external_test:
        coh = ds.manifest["cohort"].iloc[idx].to_numpy()
        if args.external_test not in set(coh):
            sys.exit(f"--external-test {args.external_test}: no such cohort")
        summary, predictions = evaluation.external_test(
            ds, idx, y, task, args.features, args.model, coh != args.external_test,
            seeds=tuple(args.seed + r for r in range(args.repeats)), tr=tr,
            n_jobs=args.jobs, threads_per_job=args.threads_per_job, pseudo=args.pseudo_label)
    else:
        summary, predictions = evaluation.run(
            ds, idx, y, task, args.features, args.model, args.splits, args.repeats,
            args.permutations, args.seed, tr, n_jobs=args.jobs, threads_per_job=args.threads_per_job,
        )
    if args.leave_scanner_out:
        summary["leave_scanner_out"], lso_pred = evaluation.leave_scanner_out(
            ds, idx, y, task, args.features, args.model, args.seed, tr,
            n_jobs=args.jobs, threads_per_job=args.threads_per_job, return_predictions=True)

    out = ROOT / "reports/runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(
        {"task": task.name, "classes": task.classes, "features": args.features,
         "model": args.model, "counts": counts, "qc_counts": getattr(ds, "qc_counts", None), **summary}, indent=2, default=str))
    (out / "run_metadata.json").write_text(json.dumps(run_metadata.collect(
        run_id=run_id, data_package=ds.package_name, ts_variant=args.variant, task=task.name,
        features=args.features, model=args.model, atlas=args.atlas, gsr=args.gsr, cv={"splitter": "StratifiedGroupKFold by subject",
        "splits": args.splits, "repeats": args.repeats, "seed": args.seed,
        "cohorts": args.cohorts, "external_test": args.external_test},
        exclude_motion_sensitivity=args.exclude_motion_sensitivity), indent=2))
    pred_dir = ROOT / "data/derived/runs" / run_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(pred_dir / "predictions.csv", index=False)
    if args.leave_scanner_out:
        lso_pred.to_csv(pred_dir / "lso_predictions.csv", index=False)

    p = summary.get("pooled") or summary["external"]
    ci = summary.get("pooled_ci95_subject_bootstrap") or summary["external_ci95_subject_bootstrap"]
    key = "auc" if task.binary else "auc_macro_ovr"
    print(f"  pooled {key} {p[key]:.3f} [{ci[key][0]:.3f}, {ci[key][1]:.3f}], "
          f"balanced accuracy {p['balanced_accuracy']:.3f}")
    if "permutation_test" in summary:
        print(f"  permutation p = {summary['permutation_test']['p_value']:.4f}")
    print(f"  -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
