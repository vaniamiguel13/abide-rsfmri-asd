"""Does the site one-hot cause the threshold drift at unseen sites? S200 ridge with vs without it (tag u18nosite).

Stored predictions, first session per subject. 'site shift' = SD across sites (>= 20 subjects, both classes) of the
class-balanced mean logit(p): how far whole sites move up or down. Bootstrap: subjects within site and class, the same
draws for both models. Usage: python scripts/site_onehot.py"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = "data/derived/runs/*_abide_ABIDE-I+ABIDE-II_{}schaefer200tian32_over18_asd_vs_tdc_tangent-{}_logreg_bp_{}"
NAMES = ["AUC", "within-site AUC", "sens", "spec", "|sens-spec|", "mean site logit", "site shift SD"]


def load(prefix, fname, feat, tag):
    d = [x for x in sorted(glob.glob(P.format(prefix, feat, tag))) if os.path.exists(f"{x}/{fname}")][-1]
    return pd.read_csv(f"{d}/{fname}").sort_values("session").groupby("subject_id", as_index=False).first()


def stats(y, p, sites):
    pos = p >= 0.5
    se, sp = pos[y == 1].mean(), (~pos[y == 0]).mean()
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    num = den = 0
    off = []
    for a, b in sites:  # indices of ASD, TDC of each site
        k = len(a) * len(b)
        if k:
            num += (np.sign(p[a][:, None] - p[b][None]) + 1).sum() / 2
            den += k
            if len(a) + len(b) >= 20:
                off.append((z[a].mean() + z[b].mean()) / 2)
    return np.array([roc_auc_score(y, p), num / den, se, sp, abs(se - sp), np.mean(off), np.std(off, ddof=1)])


for name, prefix, fname in (("I->II", "ext-ABIDE-II_", "predictions.csv"), ("II->I", "ext-ABIDE-I_", "predictions.csv"),
                            ("LSO", "", "lso_predictions.csv")):
    try:
        a, b = load(prefix, fname, "confounds", "u18"), load(prefix, fname, "confoundsnosite", "u18nosite")
    except IndexError:
        print(f"## {name}: not finished")
        continue
    assert (a.session == b.session).all() and (a.y == b.y).all()
    y, pa, pb = a.y.to_numpy(), a.p_ASD.to_numpy(), b.p_ASD.to_numpy()
    sites = [(np.flatnonzero((a.scanner_manufacturer == s) & (y == 1)), np.flatnonzero((a.scanner_manufacturer == s) & (y == 0)))
             for s in a.scanner_manufacturer.unique()]
    A, C = stats(y, pa, sites), stats(y, pb, sites)
    rng, D = np.random.default_rng(0), []
    for _ in range(500):
        idx, new, n = [], [], 0
        for g in sites:
            q = []
            for h in g:
                idx.append(rng.choice(h, len(h)) if len(h) else h)
                q.append(np.arange(n, n + len(h)))
                n += len(h)
            new.append(q)
        i = np.concatenate(idx)
        D.append(stats(y[i], pb[i], new) - stats(y[i], pa[i], new))
    lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
    print(f"## {name}: {len(y)} subjects, correlation of the two scores {np.corrcoef(pa, pb)[0, 1]:.3f}")
    for k, v in enumerate(NAMES):
        print(f"  {v:16s} with site {A[k]:+.3f}  without {C[k]:+.3f}  change {C[k] - A[k]:+.3f} [{lo[k]:+.3f},{hi[k]:+.3f}]")
