"""Exclude ASD with no recorded clinical diagnosis (neither DSM-IV-TR subtype 1-4 nor DSM-5 ASD) and
sites left with a single class. Writes over18 + these sessions as one --exclude-sessions list."""
import numpy as np, pandas as pd
p = pd.read_csv("data/derived/runs/20261116T000201Z_abide_ABIDE-I+ABIDE-II_schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18/predictions.csv")
s = p.groupby("session").agg(subj=("subject_id","first"), site=("scanner_manufacturer","first"), y=("y","first"))
p1 = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv").replace(-9999,np.nan); p1.index="sub-"+p1.SUB_ID.astype(str)
p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1"); p2.columns=p2.columns.str.strip(); p2=p2.replace(-9999,np.nan); p2.index="sub-"+p2.SUB_ID.astype(str)
d = pd.concat([pd.to_numeric(p1.DSM_IV_TR,errors="coerce"), pd.to_numeric(p2.PDD_DSM_IV_TR,errors="coerce")]); d=d[~d.index.duplicated()]
d5 = pd.to_numeric(p2.ASD_DSM_5, errors="coerce"); d5=d5[~d5.index.duplicated()]
s["ok"] = d.reindex(s.subj).isin([1,2,3,4]).to_numpy() | (d5.reindex(s.subj) == 1).to_numpy()
drop = s[(s.y == 1) & ~s.ok].index
k = s.drop(drop)
cls = k.groupby("site").y.nunique(); was = s.groupby("site").y.nunique()
single = cls[(cls < 2) & (was.reindex(cls.index) == 2)].index   # only sites made single-class by the exclusion
drop_site = k[k.site.isin(single)].index
print("ASD without recorded diagnosis:", len(drop), "| single-class sites dropped:", list(single), "(+", len(drop_site), "sessions)")
keep = k.drop(drop_site)
print(f"kept {len(keep)} sessions: ASD {(keep.y==1).sum()}, TDC {(keep.y==0).sum()}, sites {keep.site.nunique()} (was {len(s)}, {s.site.nunique()} sites)")
over = set(open("/data/datasets/vmiguel/regqc_lists/over18.txt").read().split())
out = "/data/datasets/vmiguel/regqc_lists/u18_dxrecorded_exclude.txt"
open(out, "w").write("\n".join(sorted(over | set(drop) | set(drop_site))) + "\n")
print("wrote", out)
