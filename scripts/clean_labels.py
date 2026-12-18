"""Train on clinically unambiguous cases, test on everyone (label-noise check), under-18 ridge reference.

Thresholds fixed before any run:
  clear ASD  ADOS calibrated severity score >= 6 (ADOS-2 / Gotham CSS "autism" range; ABIDE I ADOS_GOTHAM_SEVERITY,
             ABIDE II ADOS_2_SEVERITY_TOTAL). ASD without a CSS are not "clear".
  clear TDC  SRS raw total at or below the 90th percentile of all under-18 TDC with an SRS (ABIDE I SRS_RAW_TOTAL,
             ABIDE II SRS_TOTAL_RAW); TDC without an SRS are kept (controls are screened; missing is not ambiguous).
Conditions, inside every split (only the TRAINING set changes; the test set is always complete):
  all        every training subject (the reference)
  clear      clear ASD + clear TDC
  random     random subjects with the same number of ASD and TDC as 'clear' (separates "cleaner" from "fewer")
Splits per repeat: subject-grouped CV 5-fold, leave-one-site-out (28 sites), external I->II and II->I.
Reported: pooled AUC (CV, LSO, both externals) and mean per-site AUC (LSO). Aggregates only.
Usage: python scripts/clean_labels.py --repeats 2 --jobs 3"""
import argparse
import os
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

CONDS = ["all", "clear", "random"]


def phenotype(subjects):
    num = lambda df, c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    p1 = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv").replace(-9999, np.nan)
    p1.index = "sub-" + p1.SUB_ID.astype(int).astype(str).str.zfill(7)
    if not pd.Index(subjects).isin(p1.index).any():
        p1.index = "sub-" + p1.SUB_ID.astype(int).astype(str)
    p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1")
    p2.columns = p2.columns.str.strip()
    p2 = p2.replace(-9999, np.nan)
    p2.index = "sub-" + p2.SUB_ID.astype(str)
    p2 = p2[~p2.index.duplicated()]
    both = lambda a, b: pd.concat([num(p1, a), num(p2, b)]).groupby(level=0).first().reindex(subjects).to_numpy()  # noqa: E731
    return both("ADOS_GOTHAM_SEVERITY", "ADOS_2_SEVERITY_TOTAL"), both("SRS_RAW_TOTAL", "SRS_TOTAL_RAW")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads-per-job", type=int, default=3)
    ap.add_argument("--dry", action="store_true", help="print the counts only")
    a = ap.parse_args()
    D = [Path("/data/datasets/vmiguel/abide_ts_v2"), Path("/data/datasets/vmiguel/abide2_ts_v2")]
    P = [Path.home() / "Desktop/ABIDE/participants.tsv", Path("/data/datasets/vmiguel/ABIDE2/participants_merged.tsv")]
    ds = load_abide_cohorts(D, P, ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
    idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
    drop = set(Path("/data/datasets/vmiguel/regqc_lists/over18.txt").read_text().split())
    keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy()
    idx, y = idx[keep], y[keep]
    meta = ds.manifest.iloc[idx].reset_index(drop=True)
    series = [ds.timeseries[i] for i in idx]
    groups, site, coh = meta["subject_id"].to_numpy(), meta["scanner_manufacturer"].to_numpy(), meta["cohort"].to_numpy()
    tr_val = float(meta["json_TR"].median())

    subj = pd.Series(np.arange(len(y))).groupby(groups).first()
    S_id, S_y = subj.index.to_numpy(), y[subj.to_numpy()]
    css, srs = phenotype(S_id)
    srs_cut = np.nanpercentile(srs[S_y == 0], 90)
    clear = np.where(S_y == 1, css >= 6, ~(srs > srs_cut))
    print(f"{len(S_id)} subjects: ASD {int((S_y == 1).sum())} (CSS available {int(np.isfinite(css[S_y == 1]).sum())}, "
          f"clear {int(clear[S_y == 1].sum())}); TDC {int((S_y == 0).sum())} (SRS available {int(np.isfinite(srs[S_y == 0]).sum())}, "
          f"cut-off SRS raw <= {srs_cut:.0f}, clear {int(clear[S_y == 0].sum())})", flush=True)
    for c in ("ABIDE-I", "ABIDE-II"):
        m = np.isin(S_id, groups[coh == c])
        print(f"  {c}: clear ASD {int((clear & m & (S_y == 1)).sum())}/{int((m & (S_y == 1)).sum())}, "
              f"clear TDC {int((clear & m & (S_y == 0)).sum())}/{int((m & (S_y == 0)).sum())}", flush=True)
    if a.dry:
        return

    tasks = []  # (protocol, repeat, condition, train idx, test idx, seed)
    for r in range(a.repeats):
        sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
        splits = [("CV", tr, te) for tr, te in sp.split(np.zeros(len(y)), y, groups)]
        splits += [("LSO", np.flatnonzero(site != s), np.flatnonzero(site == s))
                   for s in np.unique(site) if len(np.unique(y[site == s])) == 2]
        splits += [("ext I->II", np.flatnonzero(coh == "ABIDE-I"), np.flatnonzero(coh == "ABIDE-II")),
                   ("ext II->I", np.flatnonzero(coh == "ABIDE-II"), np.flatnonzero(coh == "ABIDE-I"))]
        for k, (proto, tr, te) in enumerate(splits):
            rng = np.random.default_rng([r, k])
            m = np.isin(S_id, groups[tr])
            cl = S_id[m & clear]
            na, nt = int((m & clear & (S_y == 1)).sum()), int((m & clear & (S_y == 0)).sum())
            rnd = np.r_[rng.choice(S_id[m & (S_y == 1)], na, replace=False), rng.choice(S_id[m & (S_y == 0)], nt, replace=False)]
            for cond, sub in (("all", S_id[m]), ("clear", cl), ("random", rnd)):
                if cond == "all" and r > 0:
                    continue  # deterministic apart from the split: one repeat is enough for the reference
                tasks.append((proto, r, cond, tr[np.isin(groups[tr], sub)], te, r))
    print(f"{len(tasks)} fits", flush=True)
    from joblib import Parallel, delayed
    done = Parallel(n_jobs=a.jobs, backend="loky", verbose=2)(
        delayed(_fold)(series, meta, y, groups, t[3], t[4], "tangent+confounds", "logreg", t[5], tr_val, a.threads_per_job)
        for t in tasks)
    rows = []
    for proto in ("CV", "LSO", "ext I->II", "ext II->I"):
        for cond in CONDS:
            for r in range(a.repeats):
                sel = [(t, d) for t, d in zip(tasks, done) if t[0] == proto and t[1] == r and t[2] == cond]
                if not sel:
                    continue
                p, per = np.full(len(y), np.nan), []
                for t, (test, pr) in sel:
                    p[test] = pr[:, 1]
                    if proto == "LSO":
                        per.append(roc_auc_score(y[test], pr[:, 1]))
                ok = ~np.isnan(p)
                rows.append(dict(protocol=proto, condition=cond, repeat=r, auc=roc_auc_score(y[ok], p[ok]),
                                 per_site=np.mean(per) if per else np.nan,
                                 n_train=np.mean([len(np.unique(groups[t[3]])) for t, _ in sel])))
    df = pd.DataFrame(rows).groupby(["protocol", "condition"], sort=False).agg(
        auc=("auc", "mean"), auc_sd=("auc", "std"), per_site=("per_site", "mean"), n_train_subjects=("n_train", "mean"))
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
