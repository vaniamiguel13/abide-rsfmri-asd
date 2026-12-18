"""Few-label adaptation to an unseen site (after Barata et al.'s context adaptation with replay, LNCS 2025,
doi 10.1007/978-3-031-99568-2_9), for the under-18 ridge reference (S200+Tian32 tangent+confounds).

Leave-one-site-out. For each held-out site with >= 15 subjects of each class: features (tangent reference,
confounds) and C are fitted on the other sites only (as in plain LSO). Then k = 0, 4, 10, 20 subjects of the
held-out site (half ASD, half TDC; all their sessions) are labelled and added to training ("replay" of the old
sites + the new local cases), with weight 1 or with weight 10 (local cases emphasised); C is kept. The model is
scored on the REMAINING sessions of that site; every k is scored on the same remaining set within a repeat
(the k=20 draw, so smaller k use a subset of those 20). 5 random draws per site. Within-site AUC only changes
by retraining: re-calibrating the intercept with the k cases would not change it.
Reported: mean per-site AUC over eligible sites, per k and weight. Aggregates only.
Usage: python scripts/site_adaptation.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abidefc.evaluation import _fold_features, make_model  # noqa: E402
from abidefc.ingestion_abide import load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402

KS, WEIGHTS, REPS, MIN_PER_CLASS = [0, 4, 10, 20], [1.0, 10.0], 5, 15


def run_site(s, series, meta, y, groups, site):
    tr, te = np.flatnonzero(site != s), np.flatnonzero(site == s)
    Xtr, Xte = _fold_features(series, meta, tr, te, "tangent+confounds", 0, float(meta["json_TR"].median()))
    gs = make_model("logreg", 0).fit(Xtr, y[tr], groups=groups[tr])
    base = gs.best_estimator_
    p0 = base.predict_proba(Xte)[:, 1]
    subj = pd.Series(te).groupby(groups[te]).first()
    S_id, S_y = subj.index.to_numpy(), y[subj.to_numpy()]
    rows = []
    for r in range(REPS):
        rng = np.random.default_rng([r, abs(hash(s)) % 2 ** 31])
        a = rng.permutation(S_id[S_y == 1])[:10]
        t = rng.permutation(S_id[S_y == 0])[:10]
        order = np.ravel(np.column_stack([a, t]))  # alternate ASD/TDC so every prefix of even length is balanced
        rest = ~np.isin(groups[te], order)
        for k in KS:
            loc = np.isin(groups[te], order[:k])
            for w in (WEIGHTS if k else [1.0]):
                if k == 0:
                    p = p0
                else:
                    X = np.vstack([Xtr, Xte[loc]])
                    yy = np.r_[y[tr], y[te][loc]]
                    sw = np.r_[np.ones(len(tr)), np.full(loc.sum(), w)]
                    p = clone(base).fit(X, yy, logisticregression__sample_weight=sw / sw.mean()).predict_proba(Xte)[:, 1]
                rows.append(dict(site=s, rep=r, k=k, w=w, auc=roc_auc_score(y[te][rest], p[rest]), n_test=int(rest.sum())))
    return rows


def main():
    D = [Path("/data/datasets/vmiguel/abide_ts_v2"), Path("/data/datasets/vmiguel/abide2_ts_v2")]
    P = [Path.home() / "Desktop/ABIDE/participants.tsv", Path("/data/datasets/vmiguel/ABIDE2/participants_merged.tsv")]
    ds = load_abide_cohorts(D, P, ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
    idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
    drop = set(Path("/data/datasets/vmiguel/regqc_lists/over18.txt").read_text().split())
    keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy()
    idx, y = idx[keep], y[keep]
    meta = ds.manifest.iloc[idx].reset_index(drop=True)
    series = [ds.timeseries[i] for i in idx]
    groups, site = meta["subject_id"].to_numpy(), meta["scanner_manufacturer"].astype(str).to_numpy()
    n = pd.DataFrame({"s": site, "g": groups, "y": y}).drop_duplicates("g").groupby(["s", "y"]).size().unstack(fill_value=0)
    elig = n.index[(n.min(axis=1) >= MIN_PER_CLASS)].tolist()
    print(f"{len(elig)} eligible sites (>= {MIN_PER_CLASS} subjects per class): {', '.join(elig)}", flush=True)
    from joblib import Parallel, delayed
    rows = sum(Parallel(n_jobs=3, backend="loky")(delayed(run_site)(s, series, meta, y, groups, site) for s in elig), [])
    df = pd.DataFrame(rows)
    per = df.groupby(["k", "w", "site"]).auc.mean().groupby(["k", "w"])
    out = pd.DataFrame({"mean_per_site_auc": per.mean(), "sd_over_sites": per.std(), "sites": per.size()})
    base = df[df.k == 0].groupby("site").auc.mean()
    gain = df.groupby(["k", "w", "site"]).auc.mean().sub(base, level="site")
    out["mean_gain_vs_k0"] = gain.groupby(["k", "w"]).mean()
    out["sites_improved"] = (gain > 0).groupby(["k", "w"]).sum()
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
