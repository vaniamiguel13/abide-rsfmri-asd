"""Per-subject counterfactual explanations of the tangent + confounds logreg (ABIDE I+II, under 18).
For each ASD scan the model classifies as ASD, find the smallest change to its tangent edges (L1, in
standardised units) that moves the score to the decision boundary, with confounds fixed and every edge
kept inside the TDC 5th-95th percentile range of the training fold (a plausible TDC connectivity).
With one linear constraint this LP is solved exactly by a greedy (fractional knapsack) pass: take edges
in order of |w| until the score reaches 0, each moved at most to its plausibility bound. Out of fold:
the model and bounds come from the 4/5 of subjects that exclude the scan."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
from sklearn.model_selection import StratifiedGroupKFold
from abidefc.ingestion_abide import load_abide_cohorts
from abidefc.labels import TASKS, select
from abidefc.features import TangentFC, Confounds
from abidefc.evaluation import make_model
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = "reports/fc_counterfactuals/"; os.makedirs(OUT, exist_ok=True)
ds = load_abide_cohorts(["/data/datasets/vmiguel/abide_ts_v2", "/data/datasets/vmiguel/abide2_ts_v2"],
                        ["/home/vmiguel/Desktop/ABIDE/participants.tsv", "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"],
                        ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
drop = set(open("/data/datasets/vmiguel/regqc_lists/over18.txt").read().split())
k = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy(); idx, y = idx[k], y[k]
meta = ds.manifest.iloc[idx].reset_index(drop=True); series = [ds.timeseries[i] for i in idx]
groups = meta["subject_id"].to_numpy()

lut = pd.read_csv("/home/vmiguel/ext/atlas_dl/Schaefer2018_200Parcels_7Networks_order.lut", sep=r"\s+", header=None)
names = list(lut[4].str.replace("7Networks_", "")) + open("/home/vmiguel/ext/atlas_dl/Tian_S2_3T_label.txt").read().split()
def net(n):
    if n.split("_")[0] in ("LH", "RH"): return n.split("_")[1]
    s = n.split("-")[0].lstrip("ap").lstrip("lm")
    return {"HIP": "HIP/AMY", "AMY": "HIP/AMY", "THA": "Thal"}.get(s, "BG")
nets = np.array([net(n) for n in names])
order = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "HIP/AMY", "Thal", "BG"]
ei, ej = np.tril_indices(232, -1); G = len(order)
gi = np.array([order.index(n) for n in nets[ei]]); gj = np.array([order.index(n) for n in nets[ej]])
blk = np.minimum(gi, gj) * G + np.maximum(gi, gj); nblk = np.bincount(blk, minlength=G * G)
L = len(ei)

def counterfactual(z, w, f, lo, hi):
    """Smallest L1 change of z (edges) so that w.z' + rest = 0; z' within [lo, hi]. f = current score > 0."""
    cap = np.where(w > 0, z - lo, hi - z).clip(min=0)          # room to move against the score
    gain = np.abs(w) * cap                                      # score reduction if the edge is moved fully
    o = np.argsort(-np.abs(w)); cum = np.cumsum(gain[o])
    m = np.searchsorted(cum, f) + 1
    if m > len(o): return None                                  # not reachable inside the plausible range
    d = np.zeros_like(z); sel = o[:m]
    d[sel] = -np.sign(w[sel]) * cap[sel]
    over = cum[m - 1] - f; last = o[m - 1]
    d[last] += np.sign(w[last]) * over / abs(w[last])           # stop exactly at the boundary
    return d

rows, maps = [], []
for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups)):
    tg = TangentFC().fit([series[i] for i in tr], meta.iloc[tr]); cf = Confounds().fit(None, meta.iloc[tr])
    Xtr = np.hstack([tg.transform([series[i] for i in tr], None), cf.transform(None, meta.iloc[tr])])
    Xte = np.hstack([tg.transform([series[i] for i in te], None), cf.transform(None, meta.iloc[te])])
    m = make_model("logreg", 0).fit(Xtr, y[tr], groups=groups[tr]).best_estimator_
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    w = lr.coef_[0][:L]; f_all = lr.decision_function(Zte)
    lo, hi = np.percentile(Ztr[y[tr] == 0, :L], [5, 95], axis=0)
    for j, i in enumerate(te):
        if y[i] != 1 or f_all[j] <= 0: continue
        d = counterfactual(Zte[j, :L], w, f_all[j], lo, hi)
        if d is None:
            rows.append(dict(session=meta.session[i], site=meta.scanner_manufacturer[i], fold=fold, score=f_all[j], reachable=False)); continue
        dx = d * sc.scale_[:L]                                  # change in tangent units
        share = np.bincount(blk, np.abs(d), G * G) / np.abs(d).sum()
        maps.append(share)
        rows.append(dict(session=meta.session[i], site=meta.scanner_manufacturer[i], fold=fold, score=f_all[j], reachable=True,
                         n_edges=int((d != 0).sum()), l1_std=np.abs(d).sum(),
                         frac_increase=float((dx > 0).sum() / max((d != 0).sum(), 1)),
                         top_block=f"{order[share.argmax() // G]}-{order[share.argmax() % G]}"))
    print(f"fold {fold}: C={m.named_steps['logisticregression'].C}, ASD correctly classified in test "
          f"{sum(1 for r in rows if r['fold'] == fold)}", flush=True)

r = pd.DataFrame(rows); r.to_csv(OUT + "per_scan.csv", index=False)
ok = r[r.reachable]; M = np.array(maps)
print(f"\nASD scans classified ASD: {len(r)}; counterfactual reachable inside TDC range: {len(ok)}")
print(f"edges to change: median {ok.n_edges.median():.0f} (IQR {ok.n_edges.quantile(.25):.0f}-{ok.n_edges.quantile(.75):.0f}) of {L}")
print(f"fraction of changed edges that must INCREASE (towards TDC): median {ok.frac_increase.median():.2f}")
print("most common top block:\n", ok.top_block.value_counts().head(8).to_string())
mean_share = M.mean(0); expected = nblk / nblk.sum()
enr = pd.DataFrame([(order[a], order[b], mean_share[a * G + b], expected[a * G + b], mean_share[a * G + b] / expected[a * G + b])
                    for a in range(G) for b in range(a, G)], columns=["net1", "net2", "mean_share", "share_if_uniform", "enrichment"])
enr.sort_values("enrichment", ascending=False).to_csv(OUT + "block_enrichment.csv", index=False)
print("\nblocks most over-represented in counterfactuals:\n", enr.sort_values("enrichment", ascending=False).head(8).round(3).to_string(index=False))
# heterogeneity: similarity of subjects' block profiles
C = np.corrcoef(M); iu = np.triu_indices(len(M), 1)
print(f"\nbetween-subject similarity of counterfactual block profiles: median r {np.median(C[iu]):.2f} (IQR {np.percentile(C[iu],25):.2f}-{np.percentile(C[iu],75):.2f})")

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
E = np.full((G, G), np.nan); S = np.full((G, G), np.nan)
for a in range(G):
    for b in range(a, G):
        E[a, b] = E[b, a] = mean_share[a * G + b] / expected[a * G + b]
im = ax[0].imshow(E, cmap="viridis"); plt.colorbar(im, ax=ax[0], fraction=0.046)
ax[0].set_title("Enrichment of each block in the counterfactual changes\n(1 = as expected from block size)", fontsize=10)
for a_ in ax[:1]:
    a_.set_xticks(range(G)); a_.set_xticklabels(order, rotation=60, ha="right"); a_.set_yticks(range(G)); a_.set_yticklabels(order)
ax[1].hist(ok.n_edges, bins=40, color="grey"); ax[1].set_xlabel("edges that must change to reach the TDC side")
ax[1].set_ylabel("ASD scans"); ax[1].set_title("How far each ASD scan is from TDC (plausible, minimal changes)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT + "counterfactuals.png", dpi=150); print("saved", OUT)
