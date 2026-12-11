"""Does the discrimination (AUC) of the under-18 models depend on age? Formal test with site held fixed.

Statistics, per protocol (CV 5x10, LSO, external I->II, external II->I) and model (reference S200 ridge,
4-way+MIL late fusion):
  H   = SD of the AUCs over 5 age bins (<9, 9-11, 11-13, 13-15, 15-18; bins fixed in the earlier look)
  D   = AUC(13-15) - AUC(all other ages)  [post hoc: this contrast was chosen after seeing the bins]
  Q   = Wald chi2 (2 df) of score x age and score x age^2 in a logistic model
        y ~ site + age + age^2 + score + score:age + score:age^2   (score = standardised logit p; continuous age)
Null distribution: ages permuted among SUBJECTS within each site (a subject keeps one age for all its
sessions), 5000 times. This keeps the site mix of every bin random under H0, so a site that is easy and
has a given age range cannot by itself produce a p < 0.05. Two-sided for D; p = (1 + #{null >= obs}) / (1 + B).
Also prints per-bin %ASD, mean FD and n sites (descriptive confounders). Aggregates only, no session ids.
Usage: python scripts/age_auc_test.py [--perm 5000]"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

RUNS = "data/derived/runs/"
C = "_over18_asd_vs_tdc_"
MODELS = ["schaefer200tian32" + C + "tangent-confounds_logreg_bp_u18", "schaefer400tian32" + C + "tangent-confounds_logreg_bp_u18atl",
          "difumo256" + C + "tangent-confounds_logreg_bp_u18atl", "schaefer200tian32" + C + "rtangent-confounds_logreg_bp_u18rt",
          "schaefer200tian32" + C + "wbag_milattn_bp_u18milattn"]
SETS = {"CV 5x10": ("*_abide_ABIDE-I+ABIDE-II_", "predictions.csv"),
        "LSO": ("*_abide_ABIDE-I+ABIDE-II_", "lso_predictions.csv"),
        "ext I->II": ("*_abide_ABIDE-I+ABIDE-II_ext-ABIDE-II_", "predictions.csv"),
        "ext II->I": ("*_abide_ABIDE-I+ABIDE-II_ext-ABIDE-I_", "predictions.csv")}
BINS = [0, 9, 11, 13, 15, 99]  # last bin 15 up to the cohort maximum


def last(pat, f):
    hits = sorted(h for h in glob.glob(RUNS + pat) if os.path.exists(f"{h}/{f}"))
    return pd.read_csv(f"{hits[-1]}/{f}").set_index("session")


def auc(y, s):
    """Mann-Whitney AUC with mid-ranks; nan if one class is missing."""
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def stats(y, s, age, site_dummies, z, two):
    b = np.digitize(age, BINS[1:-1])
    a = np.array([auc(y[b == k], s[b == k]) for k in range(5)])
    mid = b == 3
    D = auc(y[mid], s[mid]) - auc(y[~mid], s[~mid])
    ac = (age - 12) / 3
    X = np.column_stack([site_dummies, ac, ac ** 2, z, z * ac, z * ac ** 2])
    keep = two
    X = X[keep][:, np.r_[site_dummies[keep].sum(0) > 0, [True] * 5]]
    try:
        f = sm.Logit(y[keep], X).fit(disp=0, maxiter=100)
        bb, V = f.params[-2:], f.cov_params()[-2:, -2:]
        Q = float(bb @ np.linalg.solve(V, bb))
    except Exception:
        Q = np.nan
    return np.nanstd(a), D, Q, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=5000)
    a = ap.parse_args()
    p1 = pd.read_csv(os.path.expanduser("~/Desktop/ABIDE/participants.tsv"), sep="\t")
    p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/participants_merged.tsv", sep="\t")
    AGE = dict(zip(p1.participant_id, p1.age))
    AGE.update({f"sub-{i}": v for i, v in zip(p2.participant_id, p2.age_at_scan)})
    fd = {}

    def mean_fd(s, site):
        d = "/data/datasets/vmiguel/abide2_ts_v2" if site.startswith("II-") else "/data/datasets/vmiguel/abide_ts_v2"
        return float(np.load(f"{d}/per_scan/{s}.npz")["mean_fd_power"])

    for name, (pre, f) in SETS.items():
        ref = last(pre + MODELS[0], f)
        fus = np.mean([last(pre + m, f).loc[ref.index, "p_ASD"].to_numpy() for m in MODELS], 0)
        y = ref["y"].to_numpy().astype(int)
        site = ref["scanner_manufacturer"].to_numpy()
        subj = ref["subject_id"].to_numpy()
        age = ref["subject_id"].map(AGE).astype(float).to_numpy()
        assert not np.isnan(age).any(); print(f"  age {age.min():.2f}-{age.max():.2f}, n >= 18: {(age >= 18).sum()}")
        # one-class sites would be perfectly separated by their dummy: kept for AUCs, left out of the Q model
        two = pd.Series(y).groupby(site).transform("nunique").to_numpy() == 2
        D_site = pd.get_dummies(site, dtype=float).to_numpy()
        b = np.digitize(age, BINS[1:-1])
        F = np.array([fd.setdefault(s, mean_fd(s, st)) for s, st in zip(ref.index, site)])
        print(f"### {name}: {len(y)} sessions, {len(np.unique(subj))} subjects, {len(np.unique(site))} sites")
        print("  bin     n   %ASD  meanFD  sites")
        for k, lab in enumerate(["<9", "9-11", "11-13", "13-15", "15-18"]):
            m = b == k
            print(f"  {lab:6s} {m.sum():4d}  {100 * y[m].mean():4.0f}  {F[m].mean():.3f}  {len(np.unique(site[m])):3d}")
        # subject -> index map for within-site permutation of subject ages
        us, inv = np.unique(subj, return_inverse=True)
        s_age = pd.Series(age).groupby(inv).first().to_numpy()
        s_site = pd.Series(site).groupby(inv).first().to_numpy()
        groups = [np.flatnonzero(s_site == st) for st in np.unique(s_site)]
        for mname, p in (("reference", ref["p_ASD"].to_numpy()), ("4-way+MIL", fus)):
            L = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
            z = (L - L.mean()) / L.std()
            H0, D0, Q0, a0 = stats(y, p, age, D_site, z, two)
            rng = np.random.default_rng(0)
            null = np.empty((a.perm, 3))
            for i in range(a.perm):
                pa = s_age.copy()
                for g in groups:
                    pa[g] = pa[rng.permutation(g)]
                null[i] = stats(y, p, pa[inv], D_site, z, two)[:3]
            pv = lambda obs, col, two=False: (1 + np.sum((np.abs(null[:, col]) if two else null[:, col]) >= (abs(obs) if two else obs) - 1e-12)) / (1 + a.perm)  # noqa: E731
            print(f"  {mname:10s} AUC by bin {' '.join(f'{x:.3f}' for x in a0)}")
            print(f"  {'':10s} H (SD of bin AUCs) {H0:.3f} p {pv(H0, 0):.4f} | D (13-15 vs rest, post hoc) {D0:+.3f} p {pv(D0, 1, True):.4f}"
                  f" | Q (score x age, age^2; 2 df) {Q0:.2f} p {pv(Q0, 2):.4f}")


if __name__ == "__main__":
    main()
