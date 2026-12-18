"""Test-time selection per unseen site between the plain tangent (T) and the site re-centred tangent (R)
(after Barata et al., "Test-Time Selection for Robust Skin Lesion Analysis", LNCS 2023,
doi 10.1007/978-3-031-47401-9_4). No training: uses the saved predictions of the five 4-way+MIL members.

For every test site (each LSO fold, each site of the two external tests) one of T / R is chosen WITHOUT labels.
Criteria, fixed before looking at any result:
  agree (primary)  the one whose scores on that site have the higher Spearman correlation with the mean score of
                   the other three views (S400, DiFuMo, MIL attention) on that site
  conf             the one with the higher mean confidence |p - 0.5| on that site
Reported per protocol: pooled AUC and mean per-site AUC for always-T, always-R, agree, conf and the oracle
(per-site best of T/R with labels: an upper bound, not a method); then the 4-way+MIL fusion (all five) against
the same fusion keeping only the selected one of T/R (four members), DeLong on the pooled scores.
Usage: python scripts/test_time_selection.py"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_auc import delong  # noqa: E402

RUNS = "data/derived/runs/"
O = "_over18_asd_vs_tdc_"
CORES = {"T": "schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18",
         "R": "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
         "S400": "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
         "DiFuMo": "difumo256" + O + "tangent-confounds_logreg_bp_u18atl",
         "MIL": "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn"}
PROTOCOLS = {"LSO": ("", "lso_predictions.csv"), "ext I->II": ("ext-ABIDE-II_", "predictions.csv"),
             "ext II->I": ("ext-ABIDE-I_", "predictions.csv")}


def load(pre, core, f):
    hits = sorted(h for h in glob.glob(f"{RUNS}*_abide_ABIDE-I+ABIDE-II_{pre}{core}") if os.path.exists(f"{h}/{f}"))
    return pd.read_csv(f"{hits[-1]}/{f}").set_index("session")


def per_site_auc(y, s, site):
    v = [roc_auc_score(y[site == u], s[site == u]) for u in np.unique(site) if len(np.unique(y[site == u])) == 2]
    return np.mean(v)


for proto, (pre, f) in PROTOCOLS.items():
    ref = load(pre, CORES["T"], f)
    P = {k: load(pre, c, f).loc[ref.index, "p_ASD"].to_numpy() for k, c in CORES.items()}
    y = ref["y"].to_numpy().astype(int)
    site = ref["scanner_manufacturer"].astype(str).to_numpy()
    others = np.mean([P["S400"], P["DiFuMo"], P["MIL"]], axis=0)
    pick = {"agree": np.empty(len(y), bool), "conf": np.empty(len(y), bool), "oracle": np.empty(len(y), bool)}
    n_r = {k: 0 for k in pick}
    for u in np.unique(site):
        m = site == u
        ra = spearmanr(P["R"][m], others[m])[0] if m.sum() > 2 else -1
        ta = spearmanr(P["T"][m], others[m])[0] if m.sum() > 2 else 0
        choice = {"agree": np.nan_to_num(ra, nan=-1) > np.nan_to_num(ta, nan=-1),
                  "conf": np.abs(P["R"][m] - .5).mean() > np.abs(P["T"][m] - .5).mean()}
        if len(np.unique(y[m])) == 2:
            choice["oracle"] = roc_auc_score(y[m], P["R"][m]) > roc_auc_score(y[m], P["T"][m])
        else:
            choice["oracle"] = False
        for k, c in choice.items():
            pick[k][m] = c
            n_r[k] += int(c)
    S = {"always T": P["T"], "always R": P["R"]}
    S.update({k: np.where(pick[k], P["R"], P["T"]) for k in pick})
    print(f"### {proto}: {len(y)} sessions, {len(np.unique(site))} sites")
    for k, s in S.items():
        note = f"  (R chosen in {n_r[k]} sites)" if k in n_r else ""
        print(f"  {k:9s} pooled {roc_auc_score(y, s):.3f}  per-site {per_site_auc(y, s, site):.3f}{note}")
    full = np.mean([P[k] for k in CORES], axis=0)
    print(f"  4-way+MIL (5 members)          pooled {roc_auc_score(y, full):.3f}  per-site {per_site_auc(y, full, site):.3f}")
    for k in ("agree", "conf", "oracle"):
        sel = np.mean([S[k], P["S400"], P["DiFuMo"], P["MIL"]], axis=0)
        d, p = delong(y, sel, full)
        print(f"  4-way+MIL, {k:6s} T/R (4 members) pooled {roc_auc_score(y, sel):.3f}  per-site "
              f"{per_site_auc(y, sel, site):.3f}  vs 5 members diff {d:+.3f} DeLong p {p:.3f}")
