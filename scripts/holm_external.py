"""Holm-corrected table of every external comparison against the reference (S200+Tian32 tangent ridge), DeLong.

Family frozen on 11 Dec 2026, after the fusion pool was frozen and before the II->I runs of the selected
fusion's members were made:
  primary (4 tests): selected fusion (select_fusion_u18.sh, combine=prob, frozen 24-model pool) and the
    pre-specified 4-way+MIL fusion (S200 + S400 + DiFuMo + re-centred + MIL attention), each I->II and II->I;
  all (primary + post hoc): every single model with external predictions in that direction, both fusions
    on the site-disjoint subsets (test sites absent from training).
Holm is applied twice: within the primary set and over all tests. Aggregates only.
Usage: python scripts/holm_external.py"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_auc import delong  # noqa: E402

RUNS = "data/derived/runs/"
O = "_over18_asd_vs_tdc_"
REF = "schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18"
SINGLE = {
    "S400 tangent": "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
    "DiFuMo tangent": "difumo256" + O + "tangent-confounds_logreg_bp_u18atl",
    "BASC122 tangent": "basc122" + O + "tangent-confounds_logreg_bp_u18atl",
    "re-centred tangent": "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
    "re-centred, shrunk lam10": "schaefer200tian32" + O + "rtangent10-confounds_logreg_bp_u18rs",
    "MIL attention": "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn",
    "MIL mean": "schaefer200tian32" + O + "wbag_milmean_bp_u18milmean",
    "elastic net": "schaefer200tian32" + O + "tangent-confounds_enet_bp_u18enet",
    "node strength": "schaefer200tian32" + O + "tangentnode-confounds_logreg_bp_u18node",
    "site projection": "schaefer200tian32" + O + "siteproj:tangent-confounds_logreg_bp_u18sp",
    "site weights 1/n": "schaefer200tian32" + O + "tangent-confounds_logregsw_bp_u18sw",
    "slow-4": "schaefer200tian32" + O + "tangent_s4-confounds_logreg_bp_u18sb",
    "slow-5": "schaefer200tian32" + O + "tangent_s5-confounds_logreg_bp_u18sb",
    "S400 OAS partial corr": "schaefer400tian32" + O + "pcorroas-confounds_logreg_bp_u18pc",
}
SELECTED = ["DiFuMo tangent", "re-centred tangent", "MIL mean", "BASC122 tangent", "elastic net", "node strength",
            "site projection", "re-centred, shrunk lam10"]
FOURWAY = ["reference", "S400 tangent", "DiFuMo tangent", "re-centred tangent", "MIL attention"]
DIRS = {"I->II": ("ext-ABIDE-II_", r"II-(BNI|EMC|ETHZ|GU|IU|ONRC|UCD|OHSU)_.*"),
        "II->I": ("ext-ABIDE-I_", r"CALTECH|MAX_MUN|OLIN|PITT|STANFORD|UM_1|UM_2|YALE")}


def load(ext, core):
    hits = sorted(h for h in glob.glob(f"{RUNS}*_abide_ABIDE-I+ABIDE-II_{ext}{core}") if os.path.exists(f"{h}/predictions.csv"))
    return pd.read_csv(f"{hits[-1]}/predictions.csv").set_index("session") if hits else None


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


rows = []
for d, (ext, new) in DIRS.items():
    ref = load(ext, REF)
    y = ref["y"].to_numpy().astype(int)
    P = {"reference": ref["p_ASD"].to_numpy()}
    for name, core in SINGLE.items():
        f = load(ext, core)
        if f is None:
            continue
        assert set(f.index) == set(ref.index) and (f.loc[ref.index, "y"] == ref["y"]).all(), name
        P[name] = f.loc[ref.index, "p_ASD"].to_numpy()
    fus = {"selected fusion (prob)": SELECTED, "4-way+MIL (pre-specified)": FOURWAY}
    for fname, members in fus.items():
        missing = [m for m in members if m not in P]
        if missing:
            sys.exit(f"{d}: {fname} lacks {missing}")
        P[fname] = np.mean([P[m] for m in members], axis=0)
    newm = ref["scanner_manufacturer"].astype(str).str.fullmatch(new).to_numpy()
    for name, s in P.items():
        if name == "reference":
            continue
        diff, p = delong(y, s, P["reference"])
        rows.append(dict(direction=d, subset="all test sites", model=name, auc=roc_auc_score(y, s),
                         ref_auc=roc_auc_score(y, P["reference"]), diff=diff, p=p, primary=name in fus))
    for fname in fus:
        diff, p = delong(y[newm], P[fname][newm], P["reference"][newm])
        rows.append(dict(direction=d, subset=f"site-disjoint ({newm.sum()} sessions)", model=fname,
                         auc=roc_auc_score(y[newm], P[fname][newm]), ref_auc=roc_auc_score(y[newm], P["reference"][newm]),
                         diff=diff, p=p, primary=False))

df = pd.DataFrame(rows)
df["p_holm_all"] = holm(df["p"])
df["p_holm_primary"] = np.nan
df.loc[df.primary, "p_holm_primary"] = holm(df.loc[df.primary, "p"])
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
out = df.sort_values(["primary", "direction", "p"], ascending=[False, True, True])
print(f"{len(df)} tests ({df.primary.sum()} primary); DeLong vs reference S200 tangent ridge; Holm within primary and over all")
print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
os.makedirs("reports/holm_external", exist_ok=True)
out.to_csv("reports/holm_external/holm_external.csv", index=False, float_format="%.4f")
