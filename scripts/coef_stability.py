#!/usr/bin/env python3
"""Stability of the ridge edge weights across the CV folds (ABIDE, tangent+confounds, logreg).

Refits, fold by fold, exactly the CV of run_experiment.py (StratifiedGroupKFold by subject, seeds
seed..seed+repeats-1, features and C tuned on the training fold only) and keeps the standardised
coefficients of the tuned model. Reports:
  - chosen C per fold;
  - mean pairwise Pearson correlation of the edge-weight vectors between folds;
  - top-k stability: per fold the k = 1% largest |weights|, their selection frequency over folds and
    the mean pairwise Jaccard overlap (chance level is about k / n_edges);
  - the most stable edges (named, with sign: + pushes towards ASD) and, per network pair, the share
    of its edges that are selected in >= 50% of folds, relative to the overall share (enrichment).
Folds share ~60-80% of their training subjects, so between-fold agreement is an upper bound on
agreement between independent samples.

    python scripts/coef_stability.py <same data options as run_experiment.py> --out reports/coef_stability_u18
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abidefc.evaluation import _fit, make_model  # noqa: E402
from abidefc.features import make_features  # noqa: E402
from abidefc.ingestion_abide import load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402


def fold_coef(series, meta, y, train, features, model_name, seed, threads):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):
        f = make_features(features, seed=seed)
        s = [np.array(series[i]) for i in train]
        f.fit(s, meta.iloc[train])
        X = f.transform(s, meta.iloc[train])
        gs = _fit(make_model(model_name, seed), X, y[train], meta["subject_id"].to_numpy()[train])
        clf = gs.best_estimator_[-1]
        return clf.coef_.ravel().astype(np.float32), float(clf.C)


def roi_names(n):
    """Schaefer-200 7-network names then the 32 Tian S2 names (order of schaefer200tian32)."""
    lut = Path.home() / "ext/atlas_dl/Schaefer2018_200Parcels_7Networks_order.lut"
    tian = Path.home() / "ext/atlas_dl/Tian_S2_3T_label.txt"
    sch = [ln.split()[-1].replace("7Networks_", "") for ln in lut.read_text().splitlines()
           if ln.strip() and ln.split()[0].isdigit()]
    names = sch + [t.strip() for t in tian.read_text().splitlines() if t.strip()]
    assert len(names) == n, f"{len(names)} names for {n} ROIs"
    nets = [nm.split("_")[1] if i < len(sch) else "Subcortex" for i, nm in enumerate(names)]
    return names, nets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abide-dir", nargs="+", required=True)
    ap.add_argument("--abide-participants", nargs="+", required=True)
    ap.add_argument("--cohorts", nargs="+", required=True)
    ap.add_argument("--atlas", default="schaefer200tian32")
    ap.add_argument("--exclude-sessions", type=Path)
    ap.add_argument("--task", default="asd_vs_tdc")
    ap.add_argument("--features", default="tangent+confounds")
    ap.add_argument("--model", default="logreg")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads-per-job", type=int, default=2)
    ap.add_argument("--top", type=float, default=0.01, help="fraction of edges kept per fold")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reuse", action="store_true", help="rebuild the report from <out>/coefs.npz, no refit")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.reuse:
        z = np.load(a.out / "coefs.npz")
        return report(z["coef"], list(z["C"]), int(z["n_rois"]), a)

    task = TASKS[a.task]
    ds = load_abide_cohorts(a.abide_dir, a.abide_participants, a.cohorts, atlas=a.atlas)
    idx, y = select(ds.manifest, task)
    if a.exclude_sessions:
        keep = ~ds.manifest["session"].iloc[idx].isin(set(a.exclude_sessions.read_text().split())).to_numpy()
        idx, y = idx[keep], y[keep]
    meta = ds.manifest.iloc[idx].reset_index(drop=True)
    series = [ds.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()
    print(f"{len(y)} sessions, {len(set(groups))} subjects", flush=True)

    folds = [tr for r in range(a.repeats) for tr, _ in StratifiedGroupKFold(
        a.splits, shuffle=True, random_state=a.seed + r).split(np.zeros(len(y)), y, groups)]
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=a.jobs, backend="loky", verbose=5)(
        delayed(fold_coef)(series, meta, y, tr, a.features, a.model, a.seed + k // a.splits, a.threads_per_job)
        for k, tr in enumerate(folds))
    n = series[0].shape[0]
    L = n * (n - 1) // 2
    # the site one-hot columns depend on the sites present in each training fold, so keep only the
    # columns every fold shares: the edges, then age, mean FD and sex
    W = np.stack([w[:L + 3] for w, _ in res])
    Cs = [c for _, c in res]
    np.savez_compressed(a.out / "coefs.npz", coef=W, C=np.array(Cs), n_rois=n)
    report(W, Cs, n, a)


def report(W, Cs, n, a):
    L = n * (n - 1) // 2
    E = W[:, :L]

    pairs = list(itertools.combinations(range(len(E)), 2))
    R = np.corrcoef(E)
    r = np.array([R[i, j] for i, j in pairs])
    k = int(round(a.top * L))
    top = np.zeros_like(E, dtype=bool)
    for f in range(len(E)):
        top[f, np.argsort(-np.abs(E[f]))[:k]] = True
    jac = np.array([(top[i] & top[j]).sum() / (top[i] | top[j]).sum() for i, j in pairs])
    freq = top.mean(0)
    mean_w = E.mean(0)
    sign_agree = (np.sign(E) == np.sign(mean_w)).mean(0)

    names, nets = roi_names(n)
    iu = np.tril_indices(n, -1)   # nilearn tangent vectors (discard_diagonal) use the lower triangle
    edges = pd.DataFrame({"roi_a": np.array(names)[iu[0]], "roi_b": np.array(names)[iu[1]],
                          "net_a": np.array(nets)[iu[0]], "net_b": np.array(nets)[iu[1]],
                          "mean_weight": mean_w, "top_freq": freq, "sign_agreement": sign_agree})
    edges["net_pair"] = [" - ".join(sorted(p)) for p in zip(edges.net_a, edges.net_b)]
    edges.sort_values(["top_freq", "mean_weight"], ascending=[False, False], key=lambda s: s.abs() if s.name == "mean_weight" else s) \
         .to_csv(a.out / "edge_stability.csv", index=False)
    stable = edges.top_freq >= 0.5
    enr = edges.groupby("net_pair").agg(n_edges=("top_freq", "size"), n_stable=("top_freq", lambda s: int((s >= 0.5).sum())),
                                        mean_weight=("mean_weight", "mean"))
    enr["enrichment"] = (enr.n_stable / enr.n_edges) / max(stable.mean(), 1e-12)
    enr = enr.sort_values("enrichment", ascending=False)
    enr.to_csv(a.out / "network_enrichment.csv")

    summ = {
        "n_folds": len(E), "n_edges": L, "top_k": k,
        "C_chosen": pd.Series(Cs).value_counts().sort_index().to_dict(),
        "edge_weight_corr_between_folds": {"mean": float(r.mean()), "min": float(r.min()), "max": float(r.max())},
        "topk_jaccard": {"mean": float(jac.mean()), "chance": k / (2 * L - k)},
        "edges_in_topk_in_all_folds": int((freq == 1).sum()),
        "edges_in_topk_in_>=80%_folds": int((freq >= 0.8).sum()),
        "edges_in_topk_in_>=50%_folds": int(stable.sum()),
        "confound_weights_mean": dict(zip(["age", "mean_fd", "male"], map(float, W[:, L:L + 3].mean(0)))),
    }
    (a.out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    print("\nmost stable edges (+ = towards ASD):")
    print(edges.sort_values(["top_freq"], ascending=False).head(20)[["roi_a", "roi_b", "mean_weight", "top_freq", "sign_agreement"]].to_string(index=False))
    print("\nnetwork pairs by enrichment of stable edges:")
    print(enr.head(12).to_string())


if __name__ == "__main__":
    main()
