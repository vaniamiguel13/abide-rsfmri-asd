"""Predict symptom severity from tangent FC (pooled ABIDE I+II, under 18).
Targets: ADOS calibrated severity (CSS 1-10; ABIDE I Gotham CSS, ABIDE II ADOS-2 CSS), ASD only;
SRS raw total, ASD + TDC. Model: StandardScaler + RidgeCV on tangent+confounds (tangent reference
fitted on the training fold) vs confounds only. CV: 5 folds by subject x R repeats; leave-site-out.
Metrics: Spearman(pred, obs) pooled and WITHIN SITE (both centred by site), MAE vs train-mean
predictor; SRS also within ASD and within TDC."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "src")
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from abidefc.ingestion_abide import load_abide_cohorts
from abidefc.labels import TASKS, select
from abidefc.features import TangentFC, Confounds
from abidefc.evaluation import _progress

R = int(os.environ.get("REPEATS", 10)); JOBS = int(os.environ.get("JOBS", 4))
OUT = "reports/fc_severity/"; os.makedirs(OUT, exist_ok=True)
ds = load_abide_cohorts(["/data/datasets/vmiguel/abide_ts_v2", "/data/datasets/vmiguel/abide2_ts_v2"],
                        ["/home/vmiguel/Desktop/ABIDE/participants.tsv", "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"],
                        ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
drop = set(open("/data/datasets/vmiguel/regqc_lists/over18.txt").read().split())
k = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy(); idx, y = idx[k], y[k]
meta = ds.manifest.iloc[idx].reset_index(drop=True); series = [ds.timeseries[i] for i in idx]

p1 = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv").replace(-9999, np.nan)
p1.index = "sub-" + p1.SUB_ID.astype(str)
p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1")
p2.columns = p2.columns.str.strip(); p2 = p2.replace(-9999, np.nan); p2.index = "sub-" + p2.SUB_ID.astype(str)
def col(df, c): s = pd.to_numeric(df[c], errors="coerce"); return s[~s.index.duplicated()]
css = pd.concat([col(p1, "ADOS_GOTHAM_SEVERITY"), col(p2, "ADOS_2_SEVERITY_TOTAL")]); css = css[~css.index.duplicated()]
srs = pd.concat([col(p1, "SRS_RAW_TOTAL"), col(p2, "SRS_TOTAL_RAW")]); srs = srs[~srs.index.duplicated()]
meta["css"] = css.reindex(meta.subject_id).to_numpy(); meta["srs"] = srs.reindex(meta.subject_id).to_numpy()
meta["y"] = y

def folds(groups, seed, n=5):
    u = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(u)
    f = {g: i % n for i, g in enumerate(u)}; a = np.array([f[g] for g in groups])
    return [(np.flatnonzero(a != i), np.flatnonzero(a == i)) for i in range(n)]

def fit_pred(ser, m, t, tr, te, use_fc):
    os.environ["OMP_NUM_THREADS"] = "2"
    Ftr, Fte = [], []
    cf = Confounds().fit([ser[i] for i in tr], m.iloc[tr])
    Ftr.append(cf.transform(None, m.iloc[tr])); Fte.append(cf.transform(None, m.iloc[te]))
    if use_fc:
        tg = TangentFC().fit([ser[i] for i in tr], m.iloc[tr])
        Ftr.append(tg.transform([ser[i] for i in tr], None)); Fte.append(tg.transform([ser[i] for i in te], None))
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 6, 15))).fit(np.hstack(Ftr), t[tr])
    return te, mdl.predict(np.hstack(Fte)), t[tr].mean()

def metrics(obs, pred, base, site):
    d = pd.DataFrame({"o": obs, "p": pred, "b": base, "s": site})
    w = d.assign(o=d.o - d.groupby("s").o.transform("mean"), p=d.p - d.groupby("s").p.transform("mean"))
    return dict(rho=spearmanr(d.o, d.p)[0], rho_within_site=spearmanr(w.o, w.p)[0],
                mae=np.abs(d.o - d.p).mean(), mae_mean=np.abs(d.o - d.b).mean())

rows, preds = [], {}
for target, mask in [("CSS (ASD)", (meta.y == 1) & meta.css.notna()), ("SRS (ASD+TDC)", meta.srs.notna())]:
    tcol = "css" if target.startswith("CSS") else "srs"
    m = meta[mask].reset_index(drop=True); ser = [series[i] for i in np.flatnonzero(mask)]; t = m[tcol].to_numpy(float)
    sites = m.scanner_manufacturer.to_numpy()
    print(f"\n### {target}: n={len(m)} sessions, {m.subject_id.nunique()} subjects, {len(set(sites))} sites, "
          f"mean {t.mean():.1f} sd {t.std():.1f}", flush=True)
    for feat, use_fc in [("tangent+confounds", True), ("confounds only", False)]:
        jobs = [(r, tr, te) for r in range(R) for tr, te in folds(m.subject_id.to_numpy(), r)]
        out = _progress(Parallel(n_jobs=JOBS, return_as="generator")(delayed(fit_pred)(ser, m, t, tr, te, use_fc) for _, tr, te in jobs), len(jobs), f"{target} {feat} CV")
        P = np.full((R, len(t)), np.nan); B = np.full((R, len(t)), np.nan)
        for (r, _, _), (te, p, b) in zip(jobs, out): P[r, te] = p; B[r, te] = b
        per = [metrics(t, P[r], B[r], sites) for r in range(R)]
        cv = {k: np.mean([x[k] for x in per]) for k in per[0]}; cv_sd = np.std([x["rho"] for x in per])
        # leave-site-out (sites with >= 10 sessions held out; the rest always train)
        big = [s for s in np.unique(sites) if (sites == s).sum() >= 10]
        lo = _progress(Parallel(n_jobs=JOBS, return_as="generator")(delayed(fit_pred)(ser, m, t, np.flatnonzero(sites != s), np.flatnonzero(sites == s), use_fc) for s in big), len(big), f"{target} {feat} LSO")
        Pl = np.full(len(t), np.nan); Bl = np.full(len(t), np.nan)
        for te, p, b in lo: Pl[te] = p; Bl[te] = b
        ok = ~np.isnan(Pl); lso = metrics(t[ok], Pl[ok], Bl[ok], sites[ok])
        persite = np.mean([spearmanr(t[sites == s], Pl[sites == s])[0] for s in big])
        row = dict(target=target, features=feat, n=len(t), cv_rho=cv["rho"], cv_rho_sd=cv_sd, cv_rho_within_site=cv["rho_within_site"],
                   cv_mae=cv["mae"], cv_mae_mean_pred=cv["mae_mean"], lso_rho=lso["rho"], lso_mean_site_rho=persite,
                   lso_mae=lso["mae"], lso_mae_mean_pred=lso["mae_mean"], lso_sites=len(big))
        if tcol == "srs":
            pm = np.nanmean(P, 0)
            for g, nm in [(1, "ASD"), (0, "TDC")]:
                s_ = m.y.to_numpy() == g
                w = pd.DataFrame({"o": t[s_], "p": pm[s_], "s": sites[s_]})
                w = w.assign(o=w.o - w.groupby("s").o.transform("mean"), p=w.p - w.groupby("s").p.transform("mean"))
                row[f"cv_rho_within_{nm}"] = spearmanr(t[s_], pm[s_])[0]; row[f"cv_rho_within_{nm}_site"] = spearmanr(w.o, w.p)[0]
        rows.append(row); print(pd.Series(row).to_string(), flush=True)
        preds[f"{tcol}_{feat}"] = pd.DataFrame({"session": m.session, "obs": t, "cv_pred": np.nanmean(P, 0), "lso_pred": Pl})
pd.DataFrame(rows).to_csv(OUT + "summary.csv", index=False)
for k_, v in preds.items(): v.to_csv(OUT + f"pred_{k_.replace(' ', '_').replace('+', '-')}.csv", index=False)
print("REG_DONE")
