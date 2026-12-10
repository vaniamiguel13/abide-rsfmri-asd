"""ABIDE I: out-of-fold p_ASD vs DSM-IV-TR subtype and ADOS calibrated severity (Gotham CSS)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
R = "data/derived/runs/20261116T000201Z_abide_ABIDE-I+ABIDE-II_schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18/predictions.csv"
p = pd.read_csv(R)
s = p.groupby("session").agg(subj=("subject_id", "first"), site=("scanner_manufacturer", "first"),
                             y=("y", "first"), p=("p_ASD", "mean"))
s["pc"] = s.p - s.groupby("site").p.transform("mean")
s["wrong"] = np.where(s.y == 1, s.p < 0.5, s.p >= 0.5)
ph = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv").replace(-9999, np.nan)
ph.index = "sub-" + ph.SUB_ID.astype(str); ph = ph[~ph.index.duplicated()]
for c in ["DSM_IV_TR", "ADOS_GOTHAM_SEVERITY", "ADOS_TOTAL", "AGE_AT_SCAN", "FIQ"]:
    s[c] = pd.to_numeric(ph[c], errors="coerce").reindex(s.subj).to_numpy()
a = s[(s.y == 1) & s.subj.isin(ph.index)]
print("ABIDE I ASD matched:", len(a), " misclassified", f"{a.wrong.mean():.1%}")
print("\n== DSM-IV-TR subtype (1 autism, 2 Asperger, 3 PDD-NOS, 4 Asperger-or-PDD-NOS)")
print(a.DSM_IV_TR.value_counts(dropna=False).to_dict())
for k, g in a[a.DSM_IV_TR.isin([1, 2, 3, 4])].groupby("DSM_IV_TR"):
    print(f"  {int(k)}: n={len(g):3d}  p_ASD {g.p.mean():.3f}  site-centred {g.pc.mean():+.3f}  misclassified {g.wrong.mean():.1%}")
aa = a[a.DSM_IV_TR.isin([1, 2, 3, 4])].copy(); aa["mild"] = aa.DSM_IV_TR > 1
both = sorted(set(aa[~aa.mild].site) & set(aa[aa.mild].site))
print("  sites with both autism and Asperger/PDD-NOS:", both)
b = aa[aa.site.isin(both)]
print(f"  within those sites: autism n={(~b.mild).sum()} wrong {b[~b.mild].wrong.mean():.1%} | "
      f"Asp/PDD n={b.mild.sum()} wrong {b[b.mild].wrong.mean():.1%} | site-centred MWU p="
      f"{stats.mannwhitneyu(b[~b.mild].pc, b[b.mild].pc).pvalue:.3f}")
m = smf.ols("p ~ mild + C(site)", b).fit()
print(f"  OLS p_ASD ~ mild + site: b={m.params['mild[T.True]']:+.3f}, p={m.pvalues['mild[T.True]']:.3f}")

print("\n== ADOS calibrated severity (Gotham CSS)")
g = a.dropna(subset=["ADOS_GOTHAM_SEVERITY"]).copy()
print("  n", len(g), "sites", g.site.value_counts().to_dict())
if len(g) > 20:
    r, q = stats.spearmanr(g.ADOS_GOTHAM_SEVERITY, g.pc)
    print(f"  site-centred rho {r:+.3f} (p {q:.4f})")
    g["bin"] = pd.cut(g.ADOS_GOTHAM_SEVERITY, [0, 5, 7, 10], labels=["CSS 1-5", "CSS 6-7", "CSS 8-10"])
    for k, h in g.groupby("bin", observed=True):
        print(f"  {k}: n={len(h):3d} misclassified {h.wrong.mean():.1%} p_ASD {h.p.mean():.3f}")
    h = g.dropna(subset=["AGE_AT_SCAN", "FIQ"])
    m = smf.ols("p ~ ADOS_GOTHAM_SEVERITY + AGE_AT_SCAN + FIQ + C(site)", h).fit()
    print(f"  OLS + age + FIQ + site (n={len(h)}): b={m.params['ADOS_GOTHAM_SEVERITY']:+.3f}/pt p={m.pvalues['ADOS_GOTHAM_SEVERITY']:.4f}")
g = a.dropna(subset=["ADOS_TOTAL"])
r, q = stats.spearmanr(g.ADOS_TOTAL, g.pc); print(f"\n== ADOS total (uncalibrated) n={len(g)} site-centred rho {r:+.3f} (p {q:.3f})")
