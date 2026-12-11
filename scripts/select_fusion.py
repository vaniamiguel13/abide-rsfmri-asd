"""Pick a late-fusion ensemble without looking at the external test.

Every non-empty subset of the given models is a candidate. --combine sets how members are averaged:
'prob' (mean probability, default), 'rank' (mean of per-model ranks) or 'zlogit' (mean of per-model
standardised logits); rank and z-score are taken within each evaluation unit (whole CV set, each held-out
site in LSO, the whole external set), use no labels and fit nothing, so models with over-confident
probabilities do not dominate the average. Rule, fixed before
reading the external column: highest leave-site-out per-site mean AUC (rounded to 3 decimals), ties
broken by pooled CV AUC. Only then the external ABIDE II AUC of the winner is compared with the
reference (first model) by DeLong. The top of the ranking is printed with its external AUC too, to show
how much the choice depends on the rule.

Each model is a run-id core such as schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18;
CV/LSO runs are '*_abide_ABIDE-I+ABIDE-II_<core>', external '*_abide_ABIDE-I+ABIDE-II_ext-ABIDE-II_<core>'.
'core@cvcore' takes predictions.csv from a different run (e.g. one with more CV repeats).

Usage: select_fusion.py <core> [<core> ...] [--top 20] [--combine prob|rank|zlogit]"""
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


def scale(P, mode, units=None):
    """Per-model (column) transform before averaging, within each unit (rows sharing a unit label)."""
    if mode == "prob":
        return P
    units = np.zeros(len(P)) if units is None else units
    out = np.empty_like(P, dtype=float)
    for u in np.unique(units):
        m = units == u
        if mode == "rank":
            out[m] = rankdata(P[m], axis=0) / m.sum()
        else:
            L = np.log(np.clip(P[m], 1e-6, 1 - 1e-6) / np.clip(1 - P[m], 1e-6, 1))
            out[m] = (L - L.mean(0)) / L.std(0).clip(1e-9)
    return out


def aucs(y, S):
    """AUC of every column of S (Mann-Whitney with mid-ranks)."""
    r = rankdata(np.round(S, 10), axis=0)  # rounding: equal fused scores tie regardless of BLAS order
    n1 = y.sum()
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--combine", choices=["prob", "rank", "zlogit"], default="prob")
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
    Pcv, Plso, Pext = scale(Pcv, a.combine), scale(Plso, a.combine, site), scale(Pext, a.combine)

    M = len(names)
    N = 2 ** M - 1  # subset index k is the bit mask k + 1
    bits = 1 << np.arange(M)

    def weights(ks):  # equal weights over the members of each subset; built per batch to keep memory flat
        m = ((np.asarray(ks)[:, None] + 1) & bits > 0).astype(float)
        return m / m.sum(1, keepdims=True)

    cvA, lsoA, extA = np.empty(N), np.empty(N), np.empty(N)
    for s0 in range(0, N, 4096):
        B = np.arange(s0, min(s0 + 4096, N))
        WB = weights(B).T
        cvA[B] = aucs(ycv, Pcv @ WB)
        lsoA[B] = np.mean([aucs(ylso[site == s], Plso[site == s] @ WB) for s in sites], axis=0)
        extA[B] = aucs(yext, Pext @ WB)
    # self-check of the vectorised AUC against sklearn on the full ensemble
    assert abs(cvA[-1] - roc_auc_score(ycv, np.round(Pcv @ weights([N - 1])[0], 10))) < 1e-9

    order = np.lexsort((-cvA, -np.round(lsoA, 3)))  # primary: LSO (3 decimals), then CV
    label = lambda k: " + ".join(n for i, n in enumerate(names) if (k + 1) >> i & 1)  # noqa: E731
    print(f"combine={a.combine}; {M} models, {N} candidate subsets; CV {len(ycv)} / LSO {len(ylso)} ({len(sites)} sites) / "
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
    d, p = delong(yext, Pext @ weights([win])[0], Pext[:, 0])
    print(f"WINNER {label(win)}\n  external AUC {extA[win]:.3f} vs reference {extA[0]:.3f}: "
          f"diff {d:+.3f}, DeLong p {p:.4f}")


if __name__ == "__main__":
    main()
