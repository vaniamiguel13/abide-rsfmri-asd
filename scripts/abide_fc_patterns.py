"""Which tangent-FC patterns distinguish ASD from TDC (pooled ABIDE I+II, under 18)?
A) edge-wise OLS: tangent edge ~ ASD + age + mean FD + sex + site; t of ASD, BH-FDR.
B) network blocks (7 Schaefer networks + 3 subcortical groups): mean edge t, with a within-site
   label permutation null (1000 perms) and FDR over blocks.
C) classifier activation pattern (Haufe et al. 2014): cov(feature, decision score) of the logreg on
   tangent+confounds, fitted per CV fold (5 folds); stability = mean between-fold correlation.
Descriptive: the tangent reference is the geometric mean of all subjects."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from abidefc.ingestion_abide import load_abide_cohorts
from abidefc.labels import TASKS, select
from abidefc.features import TangentFC, Confounds
from abidefc.evaluation import make_model
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = "reports/fc_patterns/"; import os; os.makedirs(OUT, exist_ok=True)
D1, P1 = "/data/datasets/vmiguel/abide_ts_v2", "/home/vmiguel/Desktop/ABIDE/participants.tsv"
D2, P2 = "/data/datasets/vmiguel/abide2_ts_v2", "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"
ds = load_abide_cohorts([D1, D2], [P1, P2], ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
task = TASKS["asd_vs_tdc"] if isinstance(TASKS, dict) and "asd_vs_tdc" in TASKS else [t for v in TASKS.values() for t in (v if isinstance(v, list) else [v]) if getattr(t, "name", "") == "asd_vs_tdc"][0]
idx, y = select(ds.manifest, task)
drop = set(open("/data/datasets/vmiguel/regqc_lists/over18.txt").read().split())
keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy(); idx, y = idx[keep], y[keep]
meta = ds.manifest.iloc[idx].reset_index(drop=True); series = [ds.timeseries[i] for i in idx]
print("sessions", len(y), "ASD", y.sum(), "TDC", (y == 0).sum(), flush=True)

# labels
lut = pd.read_csv("/home/vmiguel/ext/atlas_dl/Schaefer2018_200Parcels_7Networks_order.lut", sep=r"\s+", header=None)
names = list(lut[4].str.replace("7Networks_", "")) + open("/home/vmiguel/ext/atlas_dl/Tian_S2_3T_label.txt").read().split()
assert len(names) == 232
def net(n):
    if "_" in n and n.split("_")[0] in ("LH", "RH"): return n.split("_")[1]
    s = n.split("-")[0].lstrip("ap").lstrip("lm")
    return {"HIP": "HIP/AMY", "AMY": "HIP/AMY", "THA": "Thal"}.get(s, "BG")
nets = np.array([net(n) for n in names])
order = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "HIP/AMY", "Thal", "BG"]
print(pd.Series(nets).value_counts().reindex(order).to_dict())
iu = np.triu_indices(232, 1)   # nilearn vectorize(discard_diagonal) uses the lower triangle, row-major
il = np.tril_indices(232, -1)

X = TangentFC().fit(series, meta).transform(series, meta)
assert X.shape[1] == len(il[0])
ei, ej = il

# A) edge-wise OLS
site = pd.get_dummies(meta["scanner_manufacturer"], drop_first=True).to_numpy(float)
cov = np.column_stack([np.ones(len(y)), meta["age_at_scan"].fillna(meta["age_at_scan"].median()),
                       meta["mean_fd_power"].fillna(meta["mean_fd_power"].median()),
                       (meta["sex"] == "Male").astype(float), site])
def tstat(yy):
    Dm = np.column_stack([yy, cov]); P = np.linalg.pinv(Dm); B = P @ X
    R = X - Dm @ B; dof = len(yy) - Dm.shape[1]
    s2 = (R ** 2).sum(0) / dof; c = np.linalg.inv(Dm.T @ Dm)[0, 0]
    return B[0] / np.sqrt(s2 * c), B[0] / np.sqrt(s2)
t, d = tstat(y.astype(float))
from scipy import stats
dof = len(y) - cov.shape[1] - 1
pv = 2 * stats.t.sf(np.abs(t), dof); rej = multipletests(pv, method="fdr_bh")[0]
print(f"edges {len(t)}: FDR<.05 {rej.sum()} (ASD>TDC {(rej & (t > 0)).sum()}, ASD<TDC {(rej & (t < 0)).sum()}); max |d| {np.abs(d).max():.3f}")

# B) network blocks + within-site permutation
G = len(order); gi = np.array([order.index(n) for n in nets[ei]]); gj = np.array([order.index(n) for n in nets[ej]])
a_, b_ = np.minimum(gi, gj), np.maximum(gi, gj); blk = a_ * G + b_
def blockmean(v): return np.bincount(blk, v, G * G) / np.maximum(np.bincount(blk, minlength=G * G), 1)
obs = blockmean(t)
rng = np.random.default_rng(0); sites = meta["scanner_manufacturer"].to_numpy(); NP = 1000
null = np.empty((NP, G * G))
for k in range(NP):
    yp = y.copy()
    for s_ in np.unique(sites):
        m = sites == s_; yp[m] = rng.permutation(yp[m])
    null[k] = blockmean(tstat(yp.astype(float))[0])
    if k % 200 == 0: print("perm", k, flush=True)
valid = np.bincount(blk, minlength=G * G) > 0
pblk = (1 + (np.abs(null) >= np.abs(obs)).sum(0)) / (NP + 1)
qblk = np.full(G * G, np.nan); qblk[valid] = multipletests(pblk[valid], method="fdr_bh")[1]
rows = [(order[a], order[b], obs[a * G + b], pblk[a * G + b], qblk[a * G + b], (blk == a * G + b).sum(),
         (rej & (t > 0) & (blk == a * G + b)).sum(), (rej & (t < 0) & (blk == a * G + b)).sum())
        for a in range(G) for b in range(a, G)]
bt = pd.DataFrame(rows, columns=["net1", "net2", "mean_t", "p_perm", "q_fdr", "n_edges", "fdr_up", "fdr_down"])
bt.sort_values("p_perm").to_csv(OUT + "network_blocks.csv", index=False)
print("\n== network blocks (top 12 by p)\n", bt.sort_values("p_perm").head(12).round(4).to_string(index=False))

# top edges and nodes
top = np.argsort(-np.abs(t))[:20]
te = pd.DataFrame({"region_a": [names[i] for i in ei[top]], "region_b": [names[j] for j in ej[top]],
                   "t": t[top].round(2), "d": d[top].round(3), "fdr": rej[top]})
te.to_csv(OUT + "top_edges.csv", index=False); print("\n== top 20 edges\n", te.to_string(index=False))
node = np.zeros(232); np.add.at(node, ei, np.abs(t)); np.add.at(node, ej, np.abs(t)); node /= 231
nd = pd.DataFrame({"region": names, "network": nets, "mean_abs_t": node.round(3)}).sort_values("mean_abs_t", ascending=False)
nd.to_csv(OUT + "nodes.csv", index=False); print("\n== top 15 nodes\n", nd.head(15).to_string(index=False))

# C) Haufe pattern of the classifier
conf = Confounds().fit(series, meta).transform(series, meta)
F = np.hstack([X, conf]); groups = meta["subject_id"].to_numpy()
pats = []
for k, (tr, te_) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(F, y, groups)):
    m = make_model("logreg", 0).fit(F[tr], y[tr], groups=groups[tr]); s = m.decision_function(F[tr])
    Xc = X[tr] - X[tr].mean(0); pats.append(Xc.T @ (s - s.mean()) / (len(tr) - 1))
    print("fold", k, "C", m.best_params_, flush=True)
pats = np.array(pats); cc = np.corrcoef(pats); stab = cc[np.triu_indices(5, 1)].mean()
pat = pats.mean(0)
print(f"\nHaufe pattern stability (mean between-fold r) {stab:.3f}; corr with univariate t {np.corrcoef(pat, t)[0, 1]:.3f}")
pb = blockmean(pat / np.abs(pat).max())

# figure
def mat(v):
    M = np.full((G, G), np.nan)
    for a in range(G):
        for b in range(a, G): M[a, b] = M[b, a] = v[a * G + b]
    return M
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for k, (v, ttl) in enumerate([(obs, "Mean edge t (ASD − TDC), adjusted for age, FD, sex, site"),
                              (pb, "Classifier activation pattern (Haufe), block mean")]):
    M = mat(v); lim = np.nanmax(np.abs(M))
    im = ax[k].imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[k].set_xticks(range(G)); ax[k].set_xticklabels(order, rotation=60, ha="right"); ax[k].set_yticks(range(G)); ax[k].set_yticklabels(order)
    ax[k].set_title(ttl, fontsize=10); plt.colorbar(im, ax=ax[k], fraction=0.046)
    if k == 0:
        Q = mat(qblk)
        for a in range(G):
            for b in range(G):
                if Q[a, b] < 0.05: ax[k].text(b, a, "*", ha="center", va="center", fontsize=14)
fig.suptitle(f"ABIDE I+II <18 (n={len(y)}): red = stronger tangent connectivity in ASD; * block FDR q<.05 (within-site permutation)")
plt.tight_layout(); plt.savefig(OUT + "fc_patterns.png", dpi=150)
np.savez(OUT + "edge_stats.npz", t=t, d=d, rej=rej, pattern=pat, ei=ei, ej=ej, names=np.array(names))
print("saved", OUT)
