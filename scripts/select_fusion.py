"""Pick a late-fusion ensemble without looking at the external test.

Every non-empty subset of the given models is a candidate (mean of probabilities). Rule, fixed before
reading the external column: highest leave-site-out per-site mean AUC (rounded to 3 decimals), ties
broken by pooled CV AUC. Only then the external ABIDE II AUC of the winner is compared with the
reference (first model) by DeLong. The top of the ranking is printed with its external AUC too, to show
how much the choice depends on the rule.

Each model is a run-id core such as schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18;
CV/LSO runs are '*_abide_ABIDE-I+ABIDE-II_<core>', external '*_abide_ABIDE-I+ABIDE-II_ext-ABIDE-II_<core>'.
'core@cvcore' takes predictions.csv from a different run (e.g. one with more CV repeats).

Usage: select_fusion.py <core> [<core> ...] [--top 20]"""
import argparse
import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_auc import delong  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "data/derived/runs"


def load(core, file, ext=False):
    pat = f"*_abide_ABIDE-I+ABIDE-II_{'ext-ABIDE-II_' if ext else ''}{core}"
    hit = [h for h in sorted(glob.glob(str(RUNS / pat))) if (Path(h) / file).exists()]
    if not hit:
        sys.exit(f"no run with {file} matches {pat}")
    return pd.read_csv(Path(hit[-1]) / file).set_index("session")


def aucs(y, S):
    """AUC of every column of S (Mann-Whitney with mid-ranks)."""
    r = rankdata(S, axis=0)
    n1 = y.sum()
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--top", type=int, default=20)
ap.add_argument("--show", nargs="*", default=[], help="subsets to locate, e.g. 0+1+2 (0-based indices)")
a = ap.parse_args()

names, cv, lso, ext = [], [], [], []
for m in a.models:
    core, _, cvcore = m.partition("@")
    names.append(core.replace("_over18_asd_vs_tdc_", "_").replace("_bp", "").replace("tangent-confounds_", "").replace("schaefer", "S"))
    cv.append(load(cvcore or core, "predictions.csv"))
    lso.append(load(core, "lso_predictions.csv"))
    ext.append(load(core, "predictions.csv", ext=True))


def stack(frames, what):
    base = frames[0]
    for f, n in zip(frames[1:], names[1:]):
        if set(f.index) != set(base.index) or not (f.loc[base.index, "y"] == base["y"]).all():
            sys.exit(f"{n}: different {what} sessions or labels")
    return base, np.column_stack([f.loc[base.index, "p_ASD"].to_numpy() for f in frames])


bcv, Pcv = stack(cv, "CV")
blso, Plso = stack(lso, "LSO")
bext, Pext = stack(ext, "external")
ycv, ylso, yext = (b["y"].to_numpy().astype(int) for b in (bcv, blso, bext))
site = blso["scanner_manufacturer"].to_numpy()
sites = [s for s in np.unique(site) if len(np.unique(ylso[site == s])) == 2]

M = len(names)
masks = np.array([[(k >> i) & 1 for i in range(M)] for k in range(1, 2 ** M)], float)  # all subsets
W = masks / masks.sum(1, keepdims=True)
res_cv, res_lso, res_ext = [], [], []
for B in np.array_split(np.arange(len(W)), max(1, len(W) // 4096)):
    res_cv.append(aucs(ycv, Pcv @ W[B].T))
    res_lso.append(np.mean([aucs(ylso[site == s], Plso[site == s] @ W[B].T) for s in sites], axis=0))
    res_ext.append(aucs(yext, Pext @ W[B].T))
cvA, lsoA, extA = (np.concatenate(r) for r in (res_cv, res_lso, res_ext))
# self-check of the vectorised AUC against sklearn on the full ensemble
assert abs(cvA[-1] - roc_auc_score(ycv, Pcv.mean(1))) < 1e-9

order = np.lexsort((-cvA, -np.round(lsoA, 3)))  # primary: LSO (3 decimals), then CV
label = lambda k: " + ".join(n for n, on in zip(names, masks[k]) if on)  # noqa: E731
print(f"{M} models, {len(W)} candidate subsets; CV {len(ycv)} / LSO {len(ylso)} ({len(sites)} sites) / "
      f"external {len(yext)} sessions")
print(f"{'rank':>4} {'LSO':>6} {'CV':>6} {'ext':>6}  models")
for i, k in enumerate(order[:a.top], 1):
    print(f"{i:4d} {lsoA[k]:6.3f} {cvA[k]:6.3f} {extA[k]:6.3f}  {label(k)}")
rank = np.empty(len(order), int)
rank[order] = np.arange(1, len(order) + 1)
print(f"reference {names[0]} (subset 0) is rank {rank[0]}: LSO {lsoA[0]:.3f} CV {cvA[0]:.3f} ext {extA[0]:.3f}")
for spec in a.show:
    k = sum(1 << int(i) for i in spec.split("+")) - 1
    print(f"{spec} is rank {rank[k]}: LSO {lsoA[k]:.3f} CV {cvA[k]:.3f} ext {extA[k]:.3f}  {label(k)}")
top = order[:a.top]
print(f"external AUC over the top {a.top}: median {np.median(extA[top]):.3f}, "
      f"range {extA[top].min():.3f}-{extA[top].max():.3f}; over all subsets median {np.median(extA):.3f}")
win = order[0]
d, p = delong(yext, Pext @ W[win], Pext[:, 0])
print(f"WINNER {label(win)}\n  external AUC {extA[win]:.3f} vs reference {extA[0]:.3f}: "
      f"diff {d:+.3f}, DeLong p {p:.4f}")
