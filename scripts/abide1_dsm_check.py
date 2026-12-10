"""ABIDE I: check our ASD/TDC labels against the official DX_GROUP and inspect ASD with DSM-IV-TR = 0 or missing."""
import numpy as np, pandas as pd
from scipy import stats
R = "data/derived/runs/20261116T000201Z_abide_ABIDE-I+ABIDE-II_schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18/predictions.csv"
p = pd.read_csv(R)
s = p.groupby("session").agg(subj=("subject_id", "first"), site=("scanner_manufacturer", "first"),
                             y=("y", "first"), DX=("DX", "first"), p=("p_ASD", "mean"))
s["pc"] = s.p - s.groupby("site").p.transform("mean")
s["wrong"] = np.where(s.y == 1, s.p < 0.5, s.p >= 0.5)
ph = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv").replace(-9999, np.nan)
ph.index = "sub-" + ph.SUB_ID.astype(str); ph = ph[~ph.index.duplicated()]
bids = pd.read_csv("/home/vmiguel/Desktop/ABIDE/participants.tsv", sep="\t", na_values=["n/a", "-9999"]).set_index("participant_id")
s1 = s[s.subj.isin(ph.index)].copy()
for c in ["DX_GROUP", "DSM_IV_TR", "ADOS_TOTAL", "ADOS_GOTHAM_SEVERITY", "ADI_R_SOCIAL_TOTAL_A", "SRS_RAW_TOTAL", "AGE_AT_SCAN", "SEX", "FIQ"]:
    s1[c] = pd.to_numeric(ph[c], errors="coerce").reindex(s1.subj).to_numpy()
s1["bids_group"] = bids["group"].reindex(s1.subj).to_numpy()
print("ABIDE I sessions in run:", len(s1))
print("\n== label agreement: our y vs official DX_GROUP (1 ASD, 2 TDC)")
print(pd.crosstab(s1.y, s1.DX_GROUP, dropna=False))
print("\n== y vs DSM_IV_TR")
print(pd.crosstab(s1.y, s1.DSM_IV_TR.fillna(-1)))
odd = s1[(s1.y == 1) & (s1.DSM_IV_TR == 0)]
print("\n== ASD with DSM_IV_TR = 0")
print(odd[["site", "DX_GROUP", "bids_group", "ADOS_TOTAL", "ADOS_GOTHAM_SEVERITY", "ADI_R_SOCIAL_TOTAL_A", "SRS_RAW_TOTAL", "AGE_AT_SCAN", "FIQ", "p", "wrong"]].round(2).to_string())
na = s1[(s1.y == 1) & s1.DSM_IV_TR.isna()]
print("\n== ASD with DSM_IV_TR missing: sites", na.site.value_counts().to_dict())
print(na[["ADOS_TOTAL", "p", "wrong"]].describe().round(2).loc[["count", "mean"]])
tdc_odd = s1[(s1.y == 0) & s1.DSM_IV_TR.isin([1, 2, 3, 4])]
print("\nTDC with an ASD DSM code:", len(tdc_odd))

a = s1[s1.y == 1].copy()
a["grp"] = np.select([a.DSM_IV_TR == 0, a.DSM_IV_TR.isna()], ["DSM=0", "DSM missing"], "DSM 1-4")
print("\n== misclassification by group (ABIDE I ASD)")
for k, g in a.groupby("grp"):
    print(f"  {k:12s} n={len(g):3d}  wrong {g.wrong.mean():.1%}  p_ASD {g.p.mean():.3f}  site-centred {g.pc.mean():+.3f}")
x = a[a.grp == "DSM=0"]; sites = x.site.unique()
ref = a[(a.grp == "DSM 1-4") & a.site.isin(sites)]
print(f"  same sites, DSM 1-4: n={len(ref)} wrong {ref.wrong.mean():.1%}  p_ASD {ref.p.mean():.3f}")
print(f"  Fisher wrong DSM=0 vs DSM1-4 same sites p={stats.fisher_exact([[x.wrong.sum(), len(x)-x.wrong.sum()],[ref.wrong.sum(), len(ref)-ref.wrong.sum()]])[1]:.3f}")
print(f"  MWU site-centred p={stats.mannwhitneyu(x.pc, ref.pc).pvalue:.3f}")
