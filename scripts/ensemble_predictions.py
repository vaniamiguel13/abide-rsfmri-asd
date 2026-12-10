"""Late-fusion ensemble of several runs on the same sessions: average of the out-of-fold (or
external-test) probabilities, with fixed equal weights (nothing tuned, so no extra leakage).
Each run's predictions.csv must cover the same sessions with the same labels.

Usage: ensemble_predictions.py <run_id_glob> [<run_id_glob> ...] [--file lso_predictions.csv]
Prints the AUC of every run, of the probability average and of the rank average, with
subject-bootstrap 95% CIs; for lso_predictions.csv also the mean per-site AUC."""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--file", default="predictions.csv")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()

dirs = []
for pat in a.runs:
    hit = sorted(glob.glob(str(ROOT / "data/derived/runs" / pat)))
    hit = [h for h in hit if (Path(h) / a.file).exists()]
    if not hit:
        sys.exit(f"no run with {a.file} matches {pat}")
    dirs.append(Path(hit[-1]))           # latest matching run

frames = []
for d in dirs:
    p = pd.read_csv(d / a.file)
    site_col = [c for c in p.columns if c not in ("session", "subject_id", "DX", "y", "p_TDC", "p_ASD")][0]
    frames.append(p.set_index("session")[["subject_id", site_col, "y", "p_ASD"]].rename(columns={site_col: "site"}))
base = frames[0]
for f, d in zip(frames[1:], dirs[1:]):
    if set(f.index) != set(base.index) or not (f.loc[base.index, "y"] == base["y"]).all():
        sys.exit(f"{d.name}: different sessions or labels from {dirs[0].name}")
y = base["y"].to_numpy()
groups = base["subject_id"].to_numpy()
sites = base["site"].to_numpy()
P = np.column_stack([f.loc[base.index, "p_ASD"].to_numpy() for f in frames])
scores = {d.name[17:]: P[:, i] for i, d in enumerate(dirs)}
scores["ENSEMBLE mean prob"] = P.mean(1)
scores["ENSEMBLE mean rank"] = np.column_stack([rankdata(c) for c in P.T]).mean(1)

rng = np.random.default_rng(0)
subj = np.unique(groups)
rows = {s: np.flatnonzero(groups == s) for s in subj}
boots = [np.concatenate([rows[s] for s in rng.choice(subj, len(subj))]) for _ in range(a.boot)]
print(f"{len(y)} sessions, {len(subj)} subjects, {len(dirs)} runs, file {a.file}")
for name, s in scores.items():
    b = [roc_auc_score(y[i], s[i]) for i in boots if len(np.unique(y[i])) == 2]
    line = f"  {roc_auc_score(y, s):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
    if a.file.startswith("lso"):   # leave-site-out: probabilities from different models per site
        per = [roc_auc_score(y[sites == st], s[sites == st]) for st in np.unique(sites)
               if len(np.unique(y[sites == st])) == 2]
        line += f"  per-site mean {np.mean(per):.3f} ({len(per)} sites)"
    print(f"{line}  {name}")
if len(dirs) > 1:
    print("  correlation between runs' probabilities:\n" + np.array2string(np.corrcoef(P.T), precision=2))
