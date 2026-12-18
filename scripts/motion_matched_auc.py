"""Is head motion a shortcut? AUC on ASD/TDC samples matched for mean FD (Power), using saved predictions.

For every protocol (CV 5x10, LSO, external I->II, II->I): within each site, ASD and TDC sessions are paired 1:1
by nearest mean FD (greedy, without replacement, |difference| <= 0.02 mm). On the matched sessions motion carries
no information on diagnosis (FD-alone AUC ~ 0.5), so a model that relied on motion would drop towards 0.5.
Reported: FD-alone AUC, the reference and 4-way+MIL AUCs on all sessions and on the matched sessions, and the
same for 200 random 1:1 within-site pairings of equal size (to separate the effect of matching from that of a
smaller, more balanced sample). Aggregates only.
Usage: python scripts/motion_matched_auc.py"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

RUNS = "data/derived/runs/"
O = "_over18_asd_vs_tdc_"
FUSION = ["schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18", "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
          "difumo256" + O + "tangent-confounds_logreg_bp_u18atl", "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
          "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn"]
PROTOCOLS = {"CV 5x10": ("", "predictions.csv"), "LSO": ("", "lso_predictions.csv"),
             "ext I->II": ("ext-ABIDE-II_", "predictions.csv"), "ext II->I": ("ext-ABIDE-I_", "predictions.csv")}
CAL = 0.02


def load(pre, core, f):
    h = sorted(x for x in glob.glob(f"{RUNS}*_abide_ABIDE-I+ABIDE-II_{pre}{core}") if os.path.exists(f"{x}/{f}"))
    return pd.read_csv(f"{h[-1]}/{f}").set_index("session")


def match(fd, y, site):
    keep = []
    for s in np.unique(site):
        a = list(np.flatnonzero((site == s) & (y == 1)))
        t = list(np.flatnonzero((site == s) & (y == 0)))
        for i in sorted(a, key=lambda i: fd[i]):
            if not t:
                break
            j = min(t, key=lambda j: abs(fd[j] - fd[i]))
            if abs(fd[j] - fd[i]) <= CAL:
                keep += [i, j]
                t.remove(j)
    return np.array(keep)


def random_pairs(y, site, n_per_site, rng):
    keep = []
    for s, k in n_per_site.items():
        a = np.flatnonzero((site == s) & (y == 1))
        t = np.flatnonzero((site == s) & (y == 0))
        keep += list(rng.choice(a, k, replace=False)) + list(rng.choice(t, k, replace=False))
    return np.array(keep)


fdc = {}
for proto, (pre, f) in PROTOCOLS.items():
    ref = load(pre, FUSION[0], f)
    y = ref["y"].to_numpy().astype(int)
    site = ref["scanner_manufacturer"].astype(str).to_numpy()
    S = {"reference": ref["p_ASD"].to_numpy(),
         "4-way+MIL": np.mean([load(pre, c, f).loc[ref.index, "p_ASD"].to_numpy() for c in FUSION], axis=0)}
    fd = np.array([fdc.setdefault(s, float(np.load(
        f"/data/datasets/vmiguel/{'abide2' if st.startswith('II-') else 'abide'}_ts_v2/per_scan/{s}.npz")["mean_fd_power"]))
        for s, st in zip(ref.index, site)])
    S["FD alone"] = fd
    m = match(fd, y, site)
    n_per_site = pd.Series(site[m]).value_counts().to_dict()
    n_per_site = {k: v // 2 for k, v in n_per_site.items()}
    rng = np.random.default_rng(0)
    rnd = [random_pairs(y, site, n_per_site, rng) for _ in range(200)]
    print(f"### {proto}: all {len(y)} sessions (FD ASD {np.median(fd[y == 1]):.3f} vs TDC {np.median(fd[y == 0]):.3f}, "
          f"MWU p {mannwhitneyu(fd[y == 1], fd[y == 0]).pvalue:.2g}); matched {len(m)} sessions in {len(n_per_site)} sites "
          f"(FD {np.median(fd[m][y[m] == 1]):.3f} vs {np.median(fd[m][y[m] == 0]):.3f}, MWU p {mannwhitneyu(fd[m][y[m] == 1], fd[m][y[m] == 0]).pvalue:.2f})")
    for k, s in S.items():
        r = [roc_auc_score(y[i], s[i]) for i in rnd]
        print(f"  {k:10s} all {roc_auc_score(y, s):.3f}   FD-matched {roc_auc_score(y[m], s[m]):.3f}   "
              f"random within-site pairs of the same size {np.mean(r):.3f} [{np.percentile(r, 2.5):.3f}, {np.percentile(r, 97.5):.3f}]")
