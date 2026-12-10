"""Descriptive site analyses (ABIDE I; aggregates only, no IDs):
A. random-effects meta-analysis across sites of the ASD-TDC difference in (1) occupancy of the
   brain-ventricle (BraVe) LEiDA mode family and (2) global BOLD-CSF inflow coupling (ABIDE I+II);
B. quality of LEUVEN_1 against every other site with the same criteria;
C. baseline AUC by age band (pooled leave-site-out and CV predictions) and site AUC vs site age."""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUT = os.path.expanduser("~/abide-rsfmri-asd/reports/site_descriptive"); os.makedirs(OUT, exist_ok=True)
P1 = pd.read_csv(os.path.expanduser("~/Desktop/ABIDE/participants.tsv"), sep="\t", na_values=["n/a", "-9999"])
P1["asd"] = (P1.group == "ASD").astype(int)
rng = np.random.default_rng(0)


def hedges(a, b):
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp; J = 1 - 3 / (4 * (n1 + n2) - 9); g = J * d
    return g, (n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2))


def meta(df, col, label, min_n=5):
    rows = []
    for s, gsite in df.groupby("site"):
        a, b = gsite[gsite.asd == 1][col].dropna(), gsite[gsite.asd == 0][col].dropna()
        if len(a) >= min_n and len(b) >= min_n:
            g, v = hedges(a, b); rows.append(dict(site=s, n_asd=len(a), n_tdc=len(b), g=g, se=np.sqrt(v)))
    R = pd.DataFrame(rows); w = 1 / R.se ** 2
    fe = (w * R.g).sum() / w.sum(); Q = (w * (R.g - fe) ** 2).sum(); k = len(R)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (R.se ** 2 + tau2); re = (wr * R.g).sum() / wr.sum(); se = np.sqrt(1 / wr.sum())
    from scipy.stats import chi2, norm
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    print(f"\n[{label}] {k} sites with >= {min_n} per group | random-effects g = {re:+.3f} "
          f"[{re - 1.96 * se:+.3f}, {re + 1.96 * se:+.3f}], p = {2 * norm.sf(abs(re / se)):.4f} | "
          f"tau^2 = {tau2:.3f}, I^2 = {I2:.0f}%, Q p = {chi2.sf(Q, k - 1):.3f} | "
          f"sites with g < 0: {(R.g < 0).sum()} of {k}")
    print(R.sort_values("g").round(3).to_string(index=False))
    R.to_csv(f"{OUT}/meta_{label}.csv", index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        R2 = R.sort_values("g"); fig, ax = plt.subplots(figsize=(6, 0.32 * k + 1.2))
        y = np.arange(k)
        ax.errorbar(R2.g, y, xerr=1.96 * R2.se, fmt="s", color="#33415c", ms=4, capsize=2)
        ax.errorbar([re], [-1.2], xerr=[1.96 * se], fmt="D", color="#c0392b", ms=6, capsize=3)
        ax.axvline(0, color="grey", lw=0.8); ax.set_yticks(list(y) + [-1.2])
        ax.set_yticklabels([f"{s} ({a}/{t})" for s, a, t in zip(R2.site, R2.n_asd, R2.n_tdc)] + ["Random effects"])
        ax.set_xlabel("Hedges g (ASD - TDC)"); ax.set_title(label); fig.tight_layout()
        fig.savefig(f"{OUT}/forest_{label}.png", dpi=150); plt.close(fig)
    except Exception as e:
        print("plot skipped:", e)


# ---------- A1: BraVe family occupancy ----------
O = pd.read_csv(os.path.expanduser("~/hopf/occupancy_participants.csv"))
fam = ["K14_c8", "K15_c10", "K16_c6", "K17_c7", "K18_c9", "K19_c7", "K20_c12"]
O["brave_fo"] = O[fam].mean(axis=1) * 100
O = O.merge(P1[["participant_id", "site"]], on="participant_id", how="left", suffixes=("_code", ""))
O["asd"] = O["dx"].astype(int)
print(f"BraVe family occupancy (mean of {len(fam)} modes, % of time): ASD {O[O.asd == 1].brave_fo.mean():.2f} "
      f"vs TDC {O[O.asd == 0].brave_fo.mean():.2f} (n {len(O)}; earlier report: 1.86 vs 2.57)")
meta(O, "brave_fo", "brave_family_occupancy")

# ---------- A2: CSF inflow coupling (ABIDE I + II, measurable scans) ----------
p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1")
p2.columns = p2.columns.str.strip()
P2 = pd.DataFrame({"participant_id": "sub-" + p2.SUB_ID.astype(str), "asd": (p2.DX_GROUP == 1).astype(int), "site": p2.SITE_ID})
PP = pd.concat([P1[["participant_id", "asd", "site"]], P2]).drop_duplicates("participant_id")
C = pd.concat([pd.read_csv(f"/data/datasets/vmiguel/csf_inflow/abide{i}.csv") for i in (1, 2)])
C = C[C.csf_ok == 1].copy(); C["participant_id"] = C.session.str.split("_").str[0]
C = C.sort_values("session").drop_duplicates("participant_id").merge(PP, on="participant_id")
meta(C, "r_neg", "csf_coupling_r_neg", min_n=4)

# ---------- B: LEUVEN_1 quality, same criteria for every site ----------
rows = []
for f in sorted(glob.glob("/data/datasets/vmiguel/abide_ts_v2/per_scan/*.npz")):
    z = np.load(f); s = os.path.basename(f)[:-4]
    rows.append(dict(session=s, participant_id=s.split("_")[0], TR=float(z["TR"]), n_vols=int(z["n_vols"]),
                     fd=float(z["mean_fd_jenkinson"]), pct_fd05=float(z["pct_fd_power_gt05"]),
                     empty_rois=int(z["n_empty_rois"])))
Q = pd.DataFrame(rows).merge(P1[["participant_id", "site", "asd", "age", "sex", "fiq"]], on="participant_id")
atl = __import__("nibabel").load("/data/datasets/vmiguel/atlases/Schaefer200_7Networks_Tian32_combined_2mm.nii.gz").get_fdata() > 0
cov = []
for s in Q.session:
    sub = s.split("_")[0]
    m = glob.glob(os.path.expanduser(f"~/Desktop/ABIDE/RESULTS/output/pipeline_cpac-adni-ants-mean-best-for-csf/{sub}/ses-1/func/*res-2mm_desc-bold_mask.nii.gz"))
    cov.append(float((__import__("nibabel").load(m[0]).get_fdata()[atl] > 0).mean()) if m else np.nan)
Q["atlas_coverage"] = cov
Q["male"] = (Q.sex.astype(str).str.upper().str.startswith("M")).astype(int)
S = Q.groupby("site").agg(n=("session", "size"), TR=("TR", "median"), vols=("n_vols", "median"), age=("age", "mean"),
                          male=("male", "mean"), fiq=("fiq", "mean"), fd=("fd", "mean"), pct_fd05=("pct_fd05", "mean"),
                          empty_rois_any=("empty_rois", lambda v: (v > 0).mean()), coverage=("atlas_coverage", "median"),
                          coverage_min=("atlas_coverage", "min"))
Z = (S - S.mean()) / S.std()
print("\n[LEUVEN_1 quality vs all ABIDE I sites (all extracted scans); z = (LEUVEN_1 - site mean) / site SD]")
print(pd.DataFrame({"LEUVEN_1": S.loc["LEUVEN_1"], "all-site median": S.median(), "z": Z.loc["LEUVEN_1"]}).round(3).to_string())
print("sites most extreme on each criterion:", {c: Z[c].abs().idxmax() for c in Z.columns})
S.round(3).to_csv(f"{OUT}/site_quality.csv")

# ---------- C: AUC by age ----------
R = sorted(glob.glob(os.path.expanduser("~/abide-rsfmri-asd/data/derived/runs/*_abide_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp_imp")))[0]
for name in ("predictions.csv", "lso_predictions.csv"):
    p = pd.read_csv(f"{R}/{name}").merge(P1[["participant_id", "age"]], left_on="subject_id", right_on="participant_id")
    p["p_site_centred"] = p.groupby("scanner_manufacturer").p_ASD.transform(lambda v: v - v.mean())
    print(f"\n[{name}] AUC by age band (site-centred probabilities in brackets)")
    for lo, hi, lab in ((0, 12, "< 12 y"), (12, 18, "12-17 y"), (18, 99, ">= 18 y")):
        g = p[(p.age >= lo) & (p.age < hi)]
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(g), len(g))
            if g.y.iloc[i].nunique() == 2: bs.append(roc_auc_score(g.y.iloc[i], g.p_ASD.iloc[i]))
        print(f"  {lab:8s} n {len(g):3d} (ASD {g.y.sum():3d})  AUC {roc_auc_score(g.y, g.p_ASD):.3f} "
              f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]  ({roc_auc_score(g.y, g.p_site_centred):.3f})")
lso = pd.read_csv(f"{R}/lso_predictions.csv")
site_auc = lso.groupby("scanner_manufacturer").apply(lambda g: roc_auc_score(g.y, g.p_ASD) if g.y.nunique() == 2 else np.nan)
A = pd.DataFrame({"auc": site_auc}).join(S[["age", "n"]])
w = A.n / A.n.sum(); X = np.column_stack([np.ones(len(A)), A.age]); W = np.diag(w)
b = np.linalg.solve(X.T @ W @ X, X.T @ W @ A.auc)
print(f"\nsite LSO AUC vs site mean age (weighted by n): slope {b[1] * 10:+.3f} AUC per 10 years | "
      f"unweighted r = {np.corrcoef(A.age, A.auc)[0, 1]:+.2f}, without SBL (n=4) r = {np.corrcoef(A.drop('SBL').age, A.drop('SBL').auc)[0, 1]:+.2f}")
print("outputs in", OUT)
