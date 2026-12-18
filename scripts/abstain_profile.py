"""Who gets "I don't know"? Profile of the sessions on which the 4-way+MIL fusion abstains.

Leave-site-out predictions (every session predicted by a model that never saw its site), fused by the mean
probability of the five members. Confidence c = |p - 0.5|; "abstain" = the 20% least confident sessions (the
80%-coverage operating point). Within each class, abstained vs decided sessions are compared on clinical and
acquisition variables. Site is controlled by also using the within-site rank of c (0 = least confident of its
site, 1 = most), so a site that is uncertain overall cannot drive a correlation. Aggregates only, no ids.
Usage: python scripts/abstain_profile.py"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

RUNS = "data/derived/runs/"
O = "_over18_asd_vs_tdc_"
FUSION = ["schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18", "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
          "difumo256" + O + "tangent-confounds_logreg_bp_u18atl", "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
          "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn"]


def load(core):
    h = sorted(x for x in glob.glob(f"{RUNS}*_abide_ABIDE-I+ABIDE-II_{core}") if os.path.exists(f"{x}/lso_predictions.csv"))
    return pd.read_csv(f"{h[-1]}/lso_predictions.csv").set_index("session")


s = load(FUSION[0])[["subject_id", "scanner_manufacturer", "y"]].rename(columns={"scanner_manufacturer": "site"})
s["p"] = np.mean([load(c).loc[s.index, "p_ASD"].to_numpy() for c in FUSION], axis=0)
s["c"] = (s.p - 0.5).abs()
s["c_rank"] = s.groupby("site").c.rank(pct=True)
s["abstain"] = s.c <= s.c.quantile(0.20)
s["wrong"] = np.where(s.y == 1, s.p < 0.5, s.p >= 0.5)

num = lambda df, c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)  # noqa: E731
p1 = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv").replace(-9999, np.nan)
p1.index = "sub-" + p1.SUB_ID.astype(int).astype(str).str.zfill(7)
p1b = pd.read_csv(os.path.expanduser("~/Desktop/ABIDE/participants.tsv"), sep="\t", na_values=["n/a", "-9999"]).set_index("participant_id")
p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1")
p2.columns = p2.columns.str.strip()
p2 = p2.replace(-9999, np.nan)
p2.index = "sub-" + p2.SUB_ID.astype(str)
p2 = p2[~p2.index.duplicated()]
if not s.subject_id.isin(p1.index).any():  # ABIDE I ids without zero padding
    p1.index = "sub-" + p1.SUB_ID.astype(int).astype(str)


def both(c1, c2):
    return pd.concat([num(p1, c1), num(p2, c2)]).groupby(level=0).first().reindex(s.subject_id).to_numpy()


s["ados_css"] = both("ADOS_GOTHAM_SEVERITY", "ADOS_2_SEVERITY_TOTAL")
s["srs"] = both("SRS_RAW_TOTAL", "SRS_TOTAL_RAW")
s["fiq"] = both("FIQ", "FIQ")
s["age"] = both("AGE_AT_SCAN", "AGE_AT_SCAN")
s["dsm"] = both("DSM_IV_TR", "PDD_DSM_IV_TR")
s["med"] = both("CURRENT_MED_STATUS", "CURRENT_MED_STATUS")
s["male"] = both("SEX", "SEX") == 1
fd = {}
for ses, site in zip(s.index, s.site):
    d = "/data/datasets/vmiguel/abide2_ts_v2" if site.startswith("II-") else "/data/datasets/vmiguel/abide_ts_v2"
    fd[ses] = float(np.load(f"{d}/per_scan/{ses}.npz")["mean_fd_power"])
s["fd"] = s.index.map(fd)

print(f"{len(s)} sessions, abstain = {s.abstain.sum()} least confident (c <= {s.c.quantile(.2):.3f}); "
      f"error rate decided {s[~s.abstain].wrong.mean():.1%} vs abstained {s[s.abstain].wrong.mean():.1%}")
print(f"abstention rate ASD {s[s.y == 1].abstain.mean():.1%}, TDC {s[s.y == 0].abstain.mean():.1%}")

print("\n## By site (abstention rate; sites with >= 20 sessions)")
g = s.groupby("site").agg(n=("abstain", "size"), abstain=("abstain", "mean"), pASD=("y", "mean"))
g = g[g.n >= 20].sort_values("abstain", ascending=False)
print("  " + "  ".join(f"{k} {v.abstain:.0%} (n {v.n}, {v.pASD:.0%} ASD)" for k, v in g.iterrows()))
t = pd.crosstab(s.site, s.abstain)
print(f"  chi2 site x abstain p = {stats.chi2_contingency(t)[1]:.4f}")

print("\n## Continuous variables, within class: abstained vs decided (median, MWU p) and Spearman with confidence")
print("   (rho_site = with the within-site rank of confidence; negative rho = higher value -> less confident)")
for cls, lab in ((1, "ASD"), (0, "TDC")):
    a = s[s.y == cls]
    for v in ["ados_css", "srs", "fiq", "age", "fd"]:
        g = a.dropna(subset=[v])
        if len(g) < 30 or g.abstain.sum() < 5:
            continue
        x, z = g[g.abstain][v], g[~g.abstain][v]
        r, q = stats.spearmanr(g[v], g.c)
        r2, q2 = stats.spearmanr(g[v], g.c_rank)
        print(f"  {lab} {v:8s} n={len(g):4d}  abstain {x.median():6.2f} vs decided {z.median():6.2f}  MWU p {stats.mannwhitneyu(x, z).pvalue:.3f}"
              f"  | rho {r:+.3f} (p {q:.3f})  rho_site {r2:+.3f} (p {q2:.3f})")

print("\n## ASD only: does the fused score itself follow severity? (Spearman p_ASD vs score; site rank of p)")
a = s[s.y == 1].copy()
a["p_rank"] = a.groupby("site").p.rank(pct=True)
for v in ["ados_css", "srs"]:
    g = a.dropna(subset=[v])
    r, q = stats.spearmanr(g[v], g.p)
    r2, q2 = stats.spearmanr(g[v], g.p_rank)
    print(f"  {v:8s} n={len(g):4d}  rho {r:+.3f} (p {q:.3f})  within-site {r2:+.3f} (p {q2:.3f})")

print("\n## Categorical variables: abstention rate by level")
for v, labels in (("dsm", {1: "autism", 2: "Asperger", 3: "PDD-NOS"}), ("med", {0: "no medication", 1: "medication"})):
    for cls, lab in ((1, "ASD"), (0, "TDC")):
        g = s[(s.y == cls) & s[v].isin(labels)]
        if g[v].nunique() < 2 or len(g) < 30:
            continue
        rates = "  ".join(f"{labels[int(k)]} {h.abstain.mean():.0%} (n {len(h)})" for k, h in g.groupby(v))
        print(f"  {lab} {v}: {rates}  chi2 p {stats.chi2_contingency(pd.crosstab(g[v], g.abstain))[1]:.3f}")
for cls, lab in ((1, "ASD"), (0, "TDC")):
    g = s[s.y == cls]
    print(f"  {lab} sex: male {g[g.male].abstain.mean():.0%} (n {g.male.sum()})  female {g[~g.male].abstain.mean():.0%} "
          f"(n {(~g.male).sum()})  chi2 p {stats.chi2_contingency(pd.crosstab(g.male, g.abstain))[1]:.3f}")
