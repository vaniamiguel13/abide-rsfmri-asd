"""How many local cases does a new site need to fix the decision threshold of the 4-way+MIL fusion? No retraining.

Stored LSO and external predictions, first session per subject. In each site, a random pool of 20 (or 40) subjects is
set aside; the first k of them move the threshold and ALL other subjects of the site are the test set, so every k is
tested on the same subjects. Rules, fixed before looking at any result:
  labelled    logit(p) + b, b fitted on k diagnosed subjects with class-balanced logistic loss and a N(0, 1) prior
  unlabelled  threshold = median p of k subjects, diagnosis not used (assumes about half are ASD)
Per site: sensitivity, specificity, balanced accuracy, |sens - spec|. Sites weigh the same. 300 random draws; the CI of
the change against p >= 0.5 is a bootstrap over sites of their draw-averaged change. Aggregates only, no ids.
Usage: python scripts/local_threshold.py > reports/local_threshold/summary.txt"""
import glob

import numpy as np
import pandas as pd

O = "_over18_asd_vs_tdc_"
FUSION = ["schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18", "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
          "difumo256" + O + "tangent-confounds_logreg_bp_u18atl", "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
          "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn"]
DRAWS, MIN_CLASS = 300, 8


def load(prefix, fname):
    d = [pd.read_csv(sorted(glob.glob(f"data/derived/runs/*_abide_ABIDE-I+ABIDE-II_{prefix}{c}/{fname}"))[-1]).set_index("session") for c in FUSION]
    s = d[0][["subject_id", "scanner_manufacturer", "y"]].rename(columns={"scanner_manufacturer": "site"})
    s["p"] = np.mean([x.loc[s.index, "p_ASD"].to_numpy() for x in d], axis=0)
    return s.sort_index().groupby("subject_id", as_index=False).first()


def shift(z, y):
    """MAP intercept b for P(ASD) = sigmoid(z + b), classes weighted equally, prior b ~ N(0, 1)."""
    n1, n0 = y.sum(), len(y) - y.sum()
    w = np.where(y == 1, len(y) / (2 * max(n1, 1)), len(y) / (2 * max(n0, 1)))
    b = 0.0
    for _ in range(30):
        q = 1 / (1 + np.exp(-(z + b)))
        b += ((w * (y - q)).sum() - b) / ((w * q * (1 - q)).sum() + 1)
    return b


_r = np.random.default_rng(0)
_y = (_r.random(20000) < 0.3).astype(int)
assert abs(shift(_r.normal(2 * _y - 1, np.sqrt(2)) - 1.5, _y) - 1.5) < 0.1  # recovers a known shift despite 30% prevalence


def metrics(y, pos):
    se, sp = pos[y == 1].mean(), (~pos[y == 0]).mean()
    return se, sp, (se + sp) / 2, abs(se - sp)


for name, prefix, fname in (("LEAVE-SITE-OUT", "", "lso_predictions.csv"), ("EXTERNAL I->II", "ext-ABIDE-II_", "predictions.csv"),
                            ("EXTERNAL II->I", "ext-ABIDE-I_", "predictions.csv")):
    s = load(prefix, fname)
    for pool, ks in ((20, (10, 20)), (40, (10, 20, 40))):
        sites = [g for _, g in s.groupby("site") if len(g) >= pool + 20 and min(g.y.sum(), (1 - g.y).sum()) >= MIN_CLASS + pool / 4]
        rules = ["p >= 0.5"] + [f"{r} k={k}" for r in ("labelled", "unlabelled") for k in ks]
        res = np.full((len(sites), len(rules), DRAWS, 4), np.nan)
        rng = np.random.default_rng(0)
        for i, g in enumerate(sites):
            y, p = g.y.to_numpy(), np.clip(g.p.to_numpy(), 1e-4, 1 - 1e-4)
            z = np.log(p / (1 - p))
            for t in range(DRAWS):
                o = rng.permutation(len(y))
                te = o[pool:]
                if len(np.unique(y[te])) < 2:
                    continue
                pos = [z[te] >= 0] + [z[te] + shift(z[o[:k]], y[o[:k]]) >= 0 for k in ks] + [p[te] >= np.median(p[o[:k]]) for k in ks]
                res[i, :, t] = [metrics(y[te], q) for q in pos]
        m = np.nanmean(res, axis=2)  # site x rule x metric
        bs = np.random.default_rng(1).integers(0, len(sites), (2000, len(sites)))
        n = sum(len(g) for g in sites)
        print(f"\n## {name}, pool {pool}: {len(sites)} sites, {n} subjects, {n - pool * len(sites)} tested per draw")
        for j, r in enumerate(rules):
            se, sp, ba, gap = m[:, j].mean(0)
            line = f"  {r:16s} sens {se:.3f}  spec {sp:.3f}  balanced acc {ba:.3f}  |sens-spec| {gap:.3f}"
            if j:
                d = m[:, j] - m[:, 0]
                c = np.percentile(d[bs].mean(1), [2.5, 97.5], axis=0)
                line += f"   change bal.acc {d[:, 2].mean():+.3f} [{c[0, 2]:+.3f},{c[1, 2]:+.3f}]  gap {d[:, 3].mean():+.3f} [{c[0, 3]:+.3f},{c[1, 3]:+.3f}]"
            print(line)
