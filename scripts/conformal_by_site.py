#!/usr/bin/env python3
"""Conformal prediction sets and selective classification on existing predictions (no retraining).

p_ASD of one or more runs is averaged per session (several runs = probability fusion). Score of a
session for label c: s_c = 1 - p(c). Label-conditional (Mondrian) split conformal: the threshold of
class c is the ceil((n_c+1)(1-alpha))-th smallest score of the calibration sessions of class c, and
the set of a test session holds every c with s_c <= threshold. Coverage is then >= 1-alpha within
each class, if calibration and test sessions are exchangeable.

  --mode lso : leave-site-out predictions (every prediction comes from a model that never saw that
               site); each site in turn is the test set, all other sites calibrate.
  --mode ext : external ABIDE I -> II predictions; random half of the ABIDE II SITES calibrate, the
               other half are tested (a small labelled calibration sample from the new consortium),
               repeated --splits times.
Also reports selective classification: keep the fraction q of sessions with the most extreme p_ASD
(threshold from the calibration sessions) and give AUC and balanced accuracy on what is kept.

    python scripts/conformal_by_site.py '<run_glob>' [...] --mode lso --file lso_predictions.csv
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def load(globs, fname):
    parts = []
    for g in globs:
        hit = sorted(glob.glob(str(ROOT / "data/derived/runs" / g)))
        hit = [h for h in hit if (Path(h) / fname).exists()]
        assert hit, f"no run with {fname} matches {g}"
        d = pd.read_csv(Path(hit[-1]) / fname)
        parts.append(d.groupby(["session", "subject_id", "scanner_manufacturer", "y"], as_index=False)["p_ASD"].mean())
    out = parts[0]
    for i, d in enumerate(parts[1:], 1):
        out = out.merge(d[["session", "p_ASD"]], on="session", suffixes=("", f"_{i}"))
    cols = [c for c in out.columns if c.startswith("p_ASD")]
    out["p"] = out[cols].mean(1)
    return out[["session", "subject_id", "scanner_manufacturer", "y", "p"]]


def thresholds(cal, alpha):
    q = {}
    for c in (0, 1):
        s = np.sort(1 - np.where(c == 1, cal.p, 1 - cal.p)[cal.y.to_numpy() == c])
        k = int(np.ceil((len(s) + 1) * (1 - alpha)))
        q[c] = s[k - 1] if k <= len(s) else np.inf
    return q


def sets(test, q):
    has1 = (1 - test.p) <= q[1]
    has0 = test.p <= q[0]
    return has0.to_numpy(), has1.to_numpy()


def evaluate(cal, test, alpha, keep):
    q = thresholds(cal, alpha)
    h0, h1 = sets(test, q)
    y = test.y.to_numpy()
    covered = np.where(y == 1, h1, h0)
    single = h0 ^ h1
    pred1 = h1 & ~h0
    r = {"coverage": covered.mean(), "cov_ASD": covered[y == 1].mean(), "cov_TDC": covered[y == 0].mean(),
         "singleton": single.mean(), "acc_singleton": (pred1[single] == y[single]).mean() if single.any() else np.nan,
         "empty": (~h0 & ~h1).mean()}
    for f in keep:   # selective classification: the most confident fraction f, cut-off from calibration
        cut = np.quantile(np.abs(cal.p - 0.5), 1 - f)
        m = (np.abs(test.p - 0.5) >= cut).to_numpy()
        r[f"kept@{f}"] = m.mean()
        r[f"auc@{f}"] = roc_auc_score(y[m], test.p[m]) if len(set(y[m])) == 2 else np.nan
        r[f"bacc@{f}"] = balanced_accuracy_score(y[m], test.p[m] > 0.5) if len(set(y[m])) == 2 else np.nan
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--mode", choices=["lso", "ext"], required=True)
    ap.add_argument("--file", default="predictions.csv")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--keep", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    ap.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    d = load(a.runs, a.file)
    print(f"{len(d)} sessions, {d.scanner_manufacturer.nunique()} sites, pooled AUC {roc_auc_score(d.y, d.p):.3f}")
    rng = np.random.default_rng(0)
    for alpha in a.alpha:
        rows = []
        if a.mode == "lso":
            for s in sorted(d.scanner_manufacturer.unique()):
                t = d[d.scanner_manufacturer == s]
                if t.y.nunique() < 2:
                    continue
                rows.append(evaluate(d[d.scanner_manufacturer != s], t, alpha, a.keep) | {"site": s, "n": len(t)})
        else:
            sites = np.array(sorted(d.scanner_manufacturer.unique()))
            for _ in range(a.splits):
                cal_sites = rng.choice(sites, len(sites) // 2, replace=False)
                m = d.scanner_manufacturer.isin(cal_sites)
                rows.append(evaluate(d[m], d[~m], alpha, a.keep))
        r = pd.DataFrame(rows)
        num = r.select_dtypes("number").drop(columns=["n"], errors="ignore")
        print(f"\n### alpha {alpha} (target coverage {1 - alpha:.0%}), mean over "
              f"{'sites' if a.mode == 'lso' else f'{a.splits} site splits'}")
        print(num.mean().round(3).to_string())
        if a.mode == "lso":
            print("sites below target coverage:", int((r.coverage < 1 - alpha - 0.05).sum()), "of", len(r))
            print("per-site (n, coverage, singleton, acc_singleton):")
            print(r[["site", "n", "coverage", "singleton", "acc_singleton"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
