"""Per-site performance of the baseline (tangent + confounds, ABIDE I, n=862): which sites have
low AUC, are they outliers given their size, and how much does each one pull the pooled AUC down.
Aggregates only (no IDs printed)."""
import glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = sorted(glob.glob("data/derived/runs/*_abide_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp_imp"))[0]
cv = pd.read_csv(R + "/predictions.csv"); lso = pd.read_csv(R + "/lso_predictions.csv")
P = pd.read_csv("/home/vmiguel/Desktop/ABIDE/participants.tsv", sep="\t", na_values=["n/a", "-9999"]).set_index("participant_id")
meta = []
for s in cv.session:
    z = np.load(f"/data/datasets/vmiguel/abide_ts_v2/per_scan/{s}.npz")
    meta.append((s, float(z["TR"]), float(z["mean_fd_jenkinson"]), int(z["n_vols"])))
M = pd.DataFrame(meta, columns=["session", "TR", "fd", "n_vols"]).set_index("session")
rng = np.random.default_rng(0)


def boot(y, p, n=2000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


rows = []
for site, g in cv.groupby("scanner_manufacturer"):
    gl = lso[lso.scanner_manufacturer == site]
    y, p, pl = g.y.to_numpy(), g.p_ASD.to_numpy(), gl.set_index("session").loc[g.session, "p_ASD"].to_numpy()
    lo, hi = boot(y, pl)
    sub = P.reindex(g.subject_id)
    a, t = sub[g.y.to_numpy() == 1], sub[g.y.to_numpy() == 0]
    mm = M.loc[g.session]
    rows.append(dict(site=site, n=len(g), asd=int(y.sum()), auc_cv=roc_auc_score(y, p), auc_lso=roc_auc_score(y, pl),
                     lso_ci=f"{lo:.2f}-{hi:.2f}", mean_p_lso=pl.mean(), frac_asd=y.mean(),
                     TR=mm.TR.median(), vols=int(mm.n_vols.median()), age=sub.age.mean() if "age" in sub else np.nan,
                     fd=mm.fd.mean(), fd_diff=mm.fd[y == 1].mean() - mm.fd[y == 0].mean(),
                     fiq_diff=(a.fiq.mean() - t.fiq.mean()) if "fiq" in sub else np.nan))
S = pd.DataFrame(rows).sort_values("auc_lso")
base_cv = roc_auc_score(cv.y, cv.p_ASD); base_lso = roc_auc_score(lso.y, lso.p_ASD)
S["drop_cv"] = [roc_auc_score(cv.y[cv.scanner_manufacturer != s], cv.p_ASD[cv.scanner_manufacturer != s]) - base_cv for s in S.site]
S["drop_lso_pooled"] = [roc_auc_score(lso.y[lso.scanner_manufacturer != s], lso.p_ASD[lso.scanner_manufacturer != s]) - base_lso for s in S.site]
# is a site's LSO AUC lower than expected from sampling noise alone? z vs the size-weighted mean
w = S.n / S.n.sum(); mu = float((S.auc_lso * w).sum())
se = np.sqrt(mu * (1 - mu) / np.minimum(S.asd, S.n - S.asd).clip(lower=1))      # rough Hanley-type SE
S["z_vs_mean"] = (S.auc_lso - mu) / se
pd.set_option("display.width", 220)
print(f"pooled CV AUC {base_cv:.3f} | pooled LSO AUC {base_lso:.3f} | per-site mean LSO {S.auc_lso.mean():.3f} | size-weighted {mu:.3f}")
print(S.round(3).to_string(index=False))
# pooled LSO lower than per-site mean: is it calibration (site offsets) rather than ranking?
lso2 = lso.copy()
lso2["p_c"] = lso2.groupby("scanner_manufacturer").p_ASD.transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
print(f"\npooled LSO AUC after centring probabilities within site: {roc_auc_score(lso2.y, lso2.p_c):.3f} "
      f"(site-level shifts in predicted probability explain the gap if this is close to the per-site mean)")
print("correlation across sites, LSO AUC vs: " + ", ".join(
    f"{c} {np.corrcoef(S.auc_lso, S[c].astype(float))[0, 1]:+.2f}" for c in ["n", "TR", "vols", "age", "fd", "fd_diff", "fiq_diff"] if S[c].notna().all()))
