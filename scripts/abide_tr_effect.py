"""Does the sampling interval (TR) explain where the classifier fails across sites?

For the external ABIDE I->II test and for leave-site-out (ABIDE I+II), per-site AUC is related to the
site's TR (Spearman across sites) and, for the external test, to the TR distance from the nearest
training (ABIDE I) TR. Predictions of several runs are averaged per session (the fusion).

Usage: abide_tr_effect.py --ts-dirs DIR [DIR ...] --ext RUN_GLOB [...] --lso RUN_GLOB [...]"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RUNS = Path(__file__).resolve().parents[1] / "data/derived/runs"
ap = argparse.ArgumentParser()
ap.add_argument("--ts-dirs", nargs="+", required=True)
ap.add_argument("--ext", nargs="+", required=True)
ap.add_argument("--lso", nargs="+", required=True)
a = ap.parse_args()

tr = {}
for d in a.ts_dirs:
    for f in Path(d, "per_scan").glob("sub-*.npz"):
        z = np.load(f)
        tr[str(z["sub"]) + str(z["run"])] = round(float(z["TR"]), 3)


def fused(pats, file):
    ps = []
    for pat in pats:
        hit = [h for h in sorted(glob.glob(str(RUNS / pat))) if (Path(h) / file).exists()]
        if not hit:
            sys.exit(f"no run with {file} matches {pat}")
        ps.append(pd.read_csv(Path(hit[-1]) / file).set_index("session"))
    p = ps[0][["subject_id", "scanner_manufacturer", "y"]].copy()
    p["p"] = np.mean([q.loc[p.index, "p_ASD"] for q in ps], axis=0)
    p["TR"] = p.index.map(tr)
    if p["TR"].isna().any():
        sys.exit(f"{p['TR'].isna().sum()} sessions without TR")
    return p


def per_site(p):
    rows = []
    for s, g in p.groupby("scanner_manufacturer"):
        if g["y"].nunique() == 2:
            rows.append(dict(site=s, n=len(g), TR=g["TR"].median(), TRs=sorted(g["TR"].unique()),
                             auc=roc_auc_score(g["y"], g["p"])))
    return pd.DataFrame(rows)


for name, pats, file in [("external I->II", a.ext, "predictions.csv"), ("leave-site-out I+II", a.lso, "lso_predictions.csv")]:
    p = fused(pats, file)
    t = per_site(p)
    print(f"\n## {name}: {len(p)} sessions, {len(t)} sites, pooled AUC {roc_auc_score(p['y'], p['p']):.3f}")
    if name.startswith("external"):
        lso = fused(a.lso, "lso_predictions.csv")
        train_tr = np.unique(lso.loc[~lso["scanner_manufacturer"].str.startswith("II-"), "TR"])
        t["dist"] = [np.min(np.abs(train_tr - x)) for x in t["TR"]]
        print(f"training (ABIDE I) TRs: {train_tr.tolist()}")
        seen = p["TR"].map(lambda x: np.min(np.abs(train_tr - x)) < 0.05)
        for lab, m in [("TR seen in training", seen), ("TR not seen", ~seen)]:
            if p.loc[m, "y"].nunique() == 2:
                print(f"  sessions with {lab}: n {m.sum()}, AUC {roc_auc_score(p.loc[m, 'y'], p.loc[m, 'p']):.3f}")
    print(t.sort_values("TR").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    r, pv = spearmanr(t["TR"], t["auc"])
    print(f"Spearman per-site AUC vs TR: rho {r:+.2f}, p {pv:.3f} ({len(t)} sites)")
    if "dist" in t:
        r, pv = spearmanr(t["dist"], t["auc"])
        print(f"Spearman per-site AUC vs distance to nearest training TR: rho {r:+.2f}, p {pv:.3f}")
