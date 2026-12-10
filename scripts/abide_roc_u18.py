"""ROC curves, ABIDE I+II under 18 (tangent + confounds vs confounds only): 5x10 CV, leave-site-out
(pooled predictions), and external ABIDE I -> ABIDE II. Bootstrap 95% bands. Aggregates only."""
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

R = os.path.expanduser("~/abide-rsfmri-asd/data/derived/runs/")
G = "abide_ABIDE-I+ABIDE-II_schaefer200tian32_over18_asd_vs_tdc"
runs = {"tangent": R + f"20261116T000201Z_{G}_tangent-confounds_logreg_bp_u18",
        "confounds only": sorted(glob.glob(R + f"*_{G}_confounds_logreg_bp_u18n"))[-1]}
ext = sorted(glob.glob(R + "*_abide_ABIDE-I+ABIDE-II_ext-ABIDE-II_schaefer200tian32_over18_asd_vs_tdc_tangent-confounds_logreg_bp_u18"))[-1]
rng = np.random.default_rng(0); grid = np.linspace(0, 1, 201)


def band(y, p, n=1000):
    T = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        f, t, _ = roc_curve(y[i], p[i]); T.append(np.interp(grid, f, t))
    return np.percentile(T, [2.5, 97.5], axis=0)


panels = [("5x10 cross-validation", "predictions.csv"), ("Leave-site-out (pooled)", "lso_predictions.csv")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
cols = {"tangent": "#1f4e79", "confounds only": "#9a9a9a"}
for ax, (title, fname) in zip(axes[:2], panels):
    for lab, d in runs.items():
        p = pd.read_csv(f"{d}/{fname}"); y, s = p.y.to_numpy(), p.p_ASD.to_numpy()
        f, t, _ = roc_curve(y, s); auc = roc_auc_score(y, s); lo, hi = band(y, s)
        ax.fill_between(grid, lo, hi, color=cols[lab], alpha=0.15, lw=0)
        ax.plot(f, t, color=cols[lab], lw=2, label=f"{lab}: AUC {auc:.3f}")
    ax.set_title(f"{title}\nn = {len(p)}")
files = os.listdir(ext); print("external run files:", files)
ef = [f for f in files if "pred" in f]
p = pd.read_csv(f"{ext}/{ef[0]}"); print(ef[0], p.columns.tolist()[:8], len(p))
y, s = p.y.to_numpy(), p.p_ASD.to_numpy(); f, t, _ = roc_curve(y, s); lo, hi = band(y, s)
axes[2].fill_between(grid, lo, hi, color=cols["tangent"], alpha=0.15, lw=0)
axes[2].plot(f, t, color=cols["tangent"], lw=2, label=f"tangent: AUC {roc_auc_score(y, s):.3f}")
axes[2].set_title(f"External: trained ABIDE I, tested ABIDE II\nn = {len(p)}")
for ax in axes:
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
    ax.legend(loc="lower right", fontsize=9, frameon=False); ax.set_aspect("equal")
fig.suptitle("ASD vs TDC, under 18 (ABIDE I + II), tangent connectivity + confounds", fontsize=11)
fig.tight_layout(); out = os.path.expanduser("~/abide-rsfmri-asd/reports/site_descriptive/roc_u18.png")
fig.savefig(out, dpi=150); print("saved", out)
