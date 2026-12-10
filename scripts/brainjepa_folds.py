"""Exact CV splits of run_experiment (under-18 ABIDE I+II pooled, tangent sample) for repeats with
seeds 0..R-1, so Brain-JEPA fine-tuning is evaluated on the same test folds as the tangent model.
Writes session, subject, site, cohort, y and fold_r<k>; also checks the 450-ROI series exist."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser("~/abide-rsfmri-asd/src"))
from sklearn.model_selection import StratifiedGroupKFold
from abidefc.ingestion_abide import load_abide_cohorts
from abidefc.labels import TASKS, select

D1, D2 = "/data/datasets/vmiguel/abide_ts_v2", "/data/datasets/vmiguel/abide2_ts_v2"
P1, P2 = os.path.expanduser("~/Desktop/ABIDE/participants.tsv"), "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"
ds = load_abide_cohorts([D1, D2], [P1, P2], ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
task = TASKS["asd_vs_tdc"]
idx, y = select(ds.manifest, task)
drop = set(Path("/data/datasets/vmiguel/regqc_lists/over18.txt").read_text().split())
keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy(); idx, y = idx[keep], y[keep]
m = ds.manifest.iloc[idx].reset_index(drop=True)
out = m[["session", "subject_id", "scanner_manufacturer", "cohort"]].copy(); out["y"] = y
g = m["subject_id"].to_numpy()
for r in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
    f = np.full(len(y), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r).split(np.zeros(len(y)), y, g)):
        f[te] = k
    out[f"fold_r{r}"] = f
bj = {"ABIDE-I": "/data/datasets/vmiguel/abide_ts_bj/per_scan", "ABIDE-II": "/data/datasets/vmiguel/abide2_ts_bj/per_scan"}
out["bj_file"] = [os.path.join(bj[c], s + ".npz") for s, c in zip(out.session, out.cohort)]
out["bj_ok"] = [os.path.exists(p) for p in out.bj_file]
out.to_csv(sys.argv[1], index=False)
print(len(out), "sessions,", out.subject_id.nunique(), "subjects | 450-ROI series found:", int(out.bj_ok.sum()),
      "| ASD", int(y.sum()), "| cohorts", out.cohort.value_counts().to_dict())
