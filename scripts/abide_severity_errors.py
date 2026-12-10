"""Are misclassified ASD the milder cases? Out-of-fold p_ASD (mean over repeats) vs DSM-IV subtype
(ABIDE II) and ADOS / SRS severity. Site-centred p_ASD controls for site differences."""
import numpy as np, pandas as pd
from scipy import stats
R = "data/derived/runs/20261116T000201Z_abide_ABIDE-I+ABIDE-II_schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18/predictions.csv"
p = pd.read_csv(R)
print("rows", len(p), "sessions", p.session.nunique())
s = p.groupby("session").agg(subj=("subject_id", "first"), site=("scanner_manufacturer", "first"),
                             y=("y", "first"), p=("p_ASD", "mean"))
s["pc"] = s.p - s.groupby("site").p.transform("mean")          # site-centred
s["wrong"] = np.where(s.y == 1, s.p < 0.5, s.p >= 0.5)
print(f"ASD misclassified {s[s.y==1].wrong.mean():.1%}, TDC misclassified {s[s.y==0].wrong.mean():.1%}")

p1 = pd.read_csv("/home/vmiguel/Desktop/ABIDE/participants.tsv", sep="\t", na_values=["n/a", "-9999"])
p1 = p1.set_index("participant_id")
p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1")
p2.columns = p2.columns.str.strip()
p2 = p2.replace(-9999, np.nan); p2.index = "sub-" + p2.SUB_ID.astype(str)
p2 = p2[~p2.index.duplicated()]

def num(c, df): return pd.to_numeric(df[c], errors="coerce")
s["src"] = np.where(s.subj.isin(p2.index), "II", "I")
s["dsm"] = num("PDD_DSM_IV_TR", p2).reindex(s.subj).to_numpy()
s["ados_I"] = num("ados_total", p1).reindex(s.subj).to_numpy()
s["ados_IIg"] = num("ADOS_G_TOTAL", p2).reindex(s.subj).to_numpy()
s["ados_IIcss"] = num("ADOS_2_SEVERITY_TOTAL", p2).reindex(s.subj).to_numpy()
s["srs"] = pd.concat([num("srs_raw_total", p1), num("SRS_TOTAL_RAW", p2)]).groupby(level=0).first().reindex(s.subj).to_numpy()

a = s[s.y == 1]
print("\n== ABIDE II ASD by DSM-IV-TR subtype (1 autism, 2 Asperger, 3 PDD-NOS)")
for k, g in a[a.dsm.isin([1, 2, 3])].groupby("dsm"):
    print(f"  {int(k)}: n={len(g):3d}  mean p_ASD {g.p.mean():.3f}  site-centred {g.pc.mean():+.3f}  misclassified {g.wrong.mean():.1%}")
gs = [g.pc.to_numpy() for _, g in a[a.dsm.isin([1, 2, 3])].groupby("dsm")]
if len(gs) > 1: print("  Kruskal (site-centred) p =", f"{stats.kruskal(*gs).pvalue:.3f}")
aa = a[a.dsm.isin([1, 2, 3])]
if aa.dsm.nunique() > 1:
    print("  autism vs Asperger+PDD-NOS, site-centred: MWU p =",
          f"{stats.mannwhitneyu(aa[aa.dsm==1].pc, aa[aa.dsm>1].pc).pvalue:.3f}")
    print("  sites with both:", sorted(set(aa[aa.dsm==1].site) & set(aa[aa.dsm>1].site)))

print("\n== ASD: severity vs p_ASD (Spearman, raw / site-centred)")
for c in ["ados_I", "ados_IIg", "ados_IIcss", "srs"]:
    g = a.dropna(subset=[c])
    if len(g) > 20:
        r1, q1 = stats.spearmanr(g[c], g.p); r2, q2 = stats.spearmanr(g[c], g.pc)
        print(f"  {c:10s} n={len(g):3d}  rho {r1:+.3f} (p {q1:.3f})  site-centred {r2:+.3f} (p {q2:.3f})")
        w, rgt = g[g.wrong][c], g[~g.wrong][c]
        print(f"             median wrong {w.median():.1f} vs right {rgt.median():.1f}  MWU p {stats.mannwhitneyu(w, rgt).pvalue:.3f}")

t = s[s.y == 0].dropna(subset=["srs"])
r, q = stats.spearmanr(t.srs, t.pc)
print(f"\n== TDC: SRS vs site-centred p_ASD  n={len(t)} rho {r:+.3f} (p {q:.3f})  "
      f"median SRS wrong {t[t.wrong].srs.median():.1f} vs right {t[~t.wrong].srs.median():.1f}")

print("\n== ADOS-2 CSS (ABIDE II ASD): robustness")
g = a.dropna(subset=["ados_IIcss"]).copy()
g["age"] = num("AGE_AT_SCAN", p2).reindex(g.subj).to_numpy()
g["fiq"] = num("FIQ", p2).reindex(g.subj).to_numpy()
print("  sites:", g.site.value_counts().to_dict())
g["bin"] = pd.cut(g.ados_IIcss, [0, 5, 7, 10], labels=["CSS 1-5 (leve)", "CSS 6-7", "CSS 8-10 (grave)"])
for b, h in g.groupby("bin", observed=True):
    print(f"  {b:18s} n={len(h):3d}  misclassified {h.wrong.mean():.1%}  mean p_ASD {h.p.mean():.3f}")
import statsmodels.formula.api as smf
h = g.dropna(subset=["age", "fiq"])
m = smf.ols("p ~ ados_IIcss + age + fiq + C(site)", h).fit()
print(f"  OLS p_ASD ~ CSS + age + FIQ + site (n={len(h)}): b={m.params['ados_IIcss']:+.3f}/point, p={m.pvalues['ados_IIcss']:.4f}")
within = [stats.spearmanr(x.ados_IIcss, x.p)[0] for _, x in g.groupby("site") if len(x) >= 15]
print("  within-site rho (sites n>=15):", np.round(within, 2))
