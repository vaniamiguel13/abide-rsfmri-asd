"""Calibration of predicted probabilities (no retraining), for one run or a mean-probability fusion.

For each evaluation file: Brier score and scaled Brier (1 - Brier / Brier of the prevalence),
calibration-in-the-large (intercept of logit(y) with logit(p) as offset; 0 = right overall level),
calibration slope (logistic regression of y on logit(p); 1 = right spread, < 1 = too extreme),
expected calibration error over 10 quantile bins, subject-bootstrap 95% CIs, and a reliability table.
With --by-site also intercept and slope per site. With --plot a reliability diagram per file.

Usage: calibration.py <run_glob> [<run_glob> ...] [--file predictions.csv] [--by-site] [--plot out.png]"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

RUNS = Path(__file__).resolve().parents[1] / "data/derived/runs"
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calib(y, p):
    """Brier, scaled Brier, calibration-in-the-large, slope and ECE (10 quantile bins)."""
    lp = logit(p)
    brier = np.mean((p - y) ** 2)
    prev = y.mean()
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    bins = np.array_split(np.argsort(p, kind="stable"), 10)
    ece = sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins) / len(y)
    return dict(brier=brier, sbrier=1 - brier / (prev * (1 - prev)), citl=citl, slope=slope, ece=ece)


def load(pats, file):
    ps = []
    for pat in pats:
        hit = [h for h in sorted(glob.glob(str(RUNS / pat))) if (Path(h) / file).exists()]
        if not hit:
            sys.exit(f"no run with {file} matches {pat}")
        ps.append(pd.read_csv(Path(hit[-1]) / file).set_index("session"))
    base = ps[0]
    for q in ps[1:]:
        if set(q.index) != set(base.index):
            sys.exit("runs cover different sessions")
    out = base[["subject_id", "scanner_manufacturer", "y"]].copy()
    out["p"] = np.mean([q.loc[base.index, "p_ASD"].to_numpy() for q in ps], axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--file", default="predictions.csv")
    ap.add_argument("--by-site", action="store_true")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    d = load(a.runs, a.file)
    y, p = d["y"].to_numpy(int), d["p"].to_numpy(float)
    est = calib(y, p)
    rng = np.random.default_rng(0)
    subj = d["subject_id"].to_numpy()
    rows = {s: np.flatnonzero(subj == s) for s in np.unique(subj)}
    keys = list(rows)
    boot = []
    for _ in range(a.boot):
        i = np.concatenate([rows[k] for k in rng.choice(keys, len(keys))])
        if 0 < y[i].sum() < len(i):
            boot.append(calib(y[i], p[i]))
    B = pd.DataFrame(boot)
    print(f"{a.label or ' + '.join(a.runs)}  [{a.file}]  {len(y)} sessions, {len(keys)} subjects, "
          f"prevalence {y.mean():.3f}, mean p {p.mean():.3f}")
    for k, name in [("brier", "Brier"), ("sbrier", "scaled Brier"), ("citl", "calibration-in-the-large"),
                    ("slope", "calibration slope"), ("ece", "ECE (10 bins)")]:
        lo, hi = np.percentile(B[k], [2.5, 97.5])
        print(f"  {name:26s} {est[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    tab = pd.DataFrame(dict(p=p, y=y, q=q)).groupby("q").agg(n=("y", "size"), mean_p=("p", "mean"), obs=("y", "mean"))
    print("  reliability (deciles of p): " + "  ".join(f"{r.mean_p:.2f}->{r.obs:.2f}" for r in tab.itertuples()))
    if a.by_site:
        print("  per site: site n prevalence citl slope")
        for s, g in d.groupby("scanner_manufacturer"):
            ys, ps_ = g["y"].to_numpy(int), g["p"].to_numpy(float)
            if 0 < ys.sum() < len(ys) and len(ys) >= 20:
                c = calib(ys, ps_)
                print(f"    {s:12s} {len(ys):4d} {ys.mean():.2f} {c['citl']:+.2f} {c['slope']:.2f}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
        ax.plot(tab["mean_p"], tab["obs"], "o-", color="#1f6f8b", ms=4)
        ax.set(xlabel="predicted P(ASD)", ylabel="observed ASD fraction", xlim=(0, 1), ylim=(0, 1),
               title=f"{a.label}\nslope {est['slope']:.2f}, CITL {est['citl']:+.2f}, Brier {est['brier']:.3f}")
        ax.title.set_fontsize(8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=200)


if __name__ == "__main__":
    main()
