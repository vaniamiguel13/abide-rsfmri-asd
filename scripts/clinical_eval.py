"""Clinical evaluation of the 4-way+MIL fusion (under 18) from stored predictions; nothing is retrained.

One session per subject (the first), as in a clinic. Leave-site-out (LSO): thresholds, abstention cut-offs and Platt
recalibration for each site come from the LSO predictions of the OTHER sites. External tests: p >= 0.5 and raw
probabilities only (no ABIDE I-only or II-only internal fusion predictions exist to choose a threshold from).
Subgroup AUC is within site (ASD-TDC pairs of the same site), so site mix cannot create a subgroup difference.
CIs: 1000 subject bootstraps, stratified by site and diagnosis. Aggregates only, no ids.
Usage: python scripts/clinical_eval.py > reports/clinical_eval/summary.txt"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

O = "_over18_asd_vs_tdc_"
FUSION = ["schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18", "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
          "difumo256" + O + "tangent-confounds_logreg_bp_u18atl", "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
          "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn"]
B = 1000
PREV = [0.03, 0.2, 0.5]


def load(prefix, fname):
    fs = [sorted(glob.glob(f"data/derived/runs/*_abide_ABIDE-I+ABIDE-II_{prefix}{c}/{fname}"))[-1] for c in FUSION]
    d = [pd.read_csv(f).set_index("session") for f in fs]
    s = d[0][["subject_id", "scanner_manufacturer", "y"]].rename(columns={"scanner_manufacturer": "site"})
    assert all(len(x) == len(s) and x.index.is_unique for x in d)
    s["p"] = np.mean([x.loc[s.index, "p_ASD"].to_numpy() for x in d], axis=0)
    print(f"  all sessions: n={len(s)} AUC {roc_auc_score(s.y, s.p):.3f}")
    return s.sort_index().groupby("subject_id", as_index=False).first()


def ppv_npv(se, sp, prev):
    tp, fp, tn, fn = se * prev, (1 - sp) * (1 - prev), sp * (1 - prev), (1 - se) * prev
    return tp / (tp + fp) if tp + fp else np.nan, tn / (tn + fn) if tn + fn else np.nan


assert np.allclose(ppv_npv(0.7, 0.7, 0.5), (0.7, 0.7)) and abs(ppv_npv(0.7, 0.7, 0.03)[0] - 0.0673) < 1e-3


def se_sp(y, pos):
    return pos[y == 1].mean(), (~pos[y == 0]).mean()


def within_auc(s):
    """AUC over ASD-TDC pairs of the same site."""
    num = den = 0
    for _, g in s.groupby("site"):
        k = (g.y == 1).sum() * (g.y == 0).sum()
        if k:
            num, den = num + k * roc_auc_score(g.y, g.p), den + k
    return num / den if den else np.nan


def boot(s, fn, seed=0):
    rng = np.random.default_rng(seed)
    idx = list(s.reset_index(drop=True).groupby(["site", "y"]).indices.values())
    v = np.array([fn(s.iloc[np.concatenate([rng.choice(i, len(i)) for i in idx])]) for _ in range(B)], float)
    return np.nanpercentile(v, [2.5, 97.5], axis=0)


def report(s, pos_col, label):
    pt = se_sp(s.y.to_numpy(), s[pos_col].to_numpy(bool))
    ci = boot(s, lambda b: se_sp(b.y.to_numpy(), b[pos_col].to_numpy(bool)))
    pv = "  ".join("{:.0%}: {:.0%}/{:.0%}".format(q, *ppv_npv(*pt, q)) for q in PREV)
    print(f"  {label:26s} n={len(s):4d} sens {pt[0]:.3f} [{ci[0, 0]:.3f},{ci[1, 0]:.3f}]  spec {pt[1]:.3f} "
          f"[{ci[0, 1]:.3f},{ci[1, 1]:.3f}]  PPV/NPV at prevalence {pv}")


def net_benefit(y, p, t):
    return ((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t)


def pheno():
    p1 = pd.read_csv("/data/datasets/vmiguel/ABIDE1_pheno/Phenotypic_V1_0b_preprocessed1.csv")
    p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1")
    out = []
    for d in (p1, p2):
        d.columns = d.columns.str.strip()
        e = d[["AGE_AT_SCAN", "SEX", "FIQ"]].apply(pd.to_numeric, errors="coerce")
        e.columns = ["age", "sex", "fiq"]
        e["fiq"] = e.fiq.where(e.fiq > 0)
        e.index = d.SUB_ID.astype(int)
        out.append(e[~e.index.duplicated()])
    e = pd.concat(out)
    assert e.index.is_unique
    return e


logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
if __name__ == "__main__":
    ph = pheno()
    for name, prefix, fname in (("LEAVE-SITE-OUT", "", "lso_predictions.csv"), ("EXTERNAL I->II", "ext-ABIDE-II_", "predictions.csv"),
                                ("EXTERNAL II->I", "ext-ABIDE-I_", "predictions.csv")):
        print(f"\n##### {name}")
        s = load(prefix, fname)
        s = s.join(ph, on=s.subject_id.str.replace("sub-", "").astype(int).rename("k"))
        assert s.age.notna().mean() > 0.99, s.age.notna().mean()
        lo, hi = boot(s, lambda b: roc_auc_score(b.y, b.p))
        print(f"  one per subject: n={len(s)} (ASD {s.y.sum()})  AUC {roc_auc_score(s.y, s.p):.3f} [{lo:.3f},{hi:.3f}]  within-site AUC {within_auc(s):.3f}")
        s["half"] = s.p >= 0.5
        s["conf"] = (s.p - 0.5).abs()
        lso = name.startswith("LEAVE")
        print(" Operating points")
        report(s, "half", "p >= 0.5")
        if lso:
            for lab, q, cls in (("target sens 80%", 0.2, 1), ("target sens 90%", 0.1, 1), ("target spec 80%", 0.8, 0), ("target spec 90%", 0.9, 0)):
                s["pos"] = False
                for site, g in s.groupby("site"):
                    o = s[(s.site != site) & (s.y == cls)]
                    s.loc[g.index, "pos"] = g.p >= o.p.quantile(q)
                report(s, "pos", lab)
            for site, g in s.groupby("site"):
                o = s[s.site != site]
                m = LogisticRegression(C=1e6).fit(logit(o[["p"]].to_numpy()), o.y)
                s.loc[g.index, "p_cal"] = m.predict_proba(logit(g[["p"]].to_numpy()))[:, 1]
        print(" Abstention at p >= 0.5 (keep the most confident" + ("; cut-off from the other sites)" if lso else "; cut-off = quantile of the test set itself)"))
        for cov in (0.8, 0.5):
            if lso:
                keep = pd.Series({i: s.conf[i] >= s.conf[s.site != s.site[i]].quantile(1 - cov) for i in s.index})
            else:
                keep = s.conf >= s.conf.quantile(1 - cov)
            report(s[keep], "half", f"target {cov:.0%}, kept {keep.mean():.0%}")
        p = s.p_cal if lso else s.p
        print(" Decision curve: net benefit x1000 at this sample's prevalence (" + ("Platt from other sites)" if lso else "raw p)"))
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            nb, al = net_benefit(s.y, p, t), net_benefit(s.y, np.ones(len(s)), t)
            d = boot(s.assign(q=p), lambda b: net_benefit(b.y, b.q, t) - max(net_benefit(b.y, np.ones(len(b)), t), 0))
            print(f"  threshold {t:.1f}: model {1000 * nb:+.0f}  refer all {1000 * al:+.0f}  model - best default {1000 * (nb - max(al, 0)):+.0f} [{1000 * d[0]:+.0f},{1000 * d[1]:+.0f}]")
        print(" Subgroups (within-site AUC; sens/spec at p >= 0.5)")
        male = s.sex == 1
        groups = {"male": male, "female": s.sex == 2, "age < 10": s.age < 10, "age 10-13": s.age.between(10, 13, inclusive="left"),
                  "age >= 13": s.age >= 13, "FIQ < 90": s.fiq < 90, "FIQ 90-109": s.fiq.between(90, 110, inclusive="left"),
                  "FIQ >= 110": s.fiq >= 110, "FIQ missing": s.fiq.isna()}
        for lab, k in groups.items():
            g = s[k]
            if min((g.y == 1).sum(), (g.y == 0).sum()) < 15:
                print(f"  {lab:12s} ASD {(g.y == 1).sum()} TDC {(g.y == 0).sum()}: too few")
                continue
            lo, hi = boot(g, within_auc)
            print(f"  {lab:12s} ASD {(g.y == 1).sum():3d} TDC {(g.y == 0).sum():3d}  AUC {within_auc(g):.3f} [{lo:.3f},{hi:.3f}]  "
                  "sens {:.3f} spec {:.3f}".format(*se_sp(g.y.to_numpy(), g.half.to_numpy())))
        if lso:
            print(" Added value over age + sex + FIQ (second-stage logistic, leave-site-out; subjects with FIQ)")
            g = s.dropna(subset=["fiq", "age", "sex"]).copy()
            g["lp"] = logit(g.p)
            for lab, cols in (("age+sex+FIQ", ["age", "sex", "fiq"]), ("rs-fMRI score", ["lp"]), ("both", ["age", "sex", "fiq", "lp"])):
                for site, h in g.groupby("site"):
                    o = g[g.site != site]
                    g.loc[h.index, lab] = make_pipeline(StandardScaler(), LogisticRegression()).fit(o[cols], o.y).predict_proba(h[cols])[:, 1]
                w = within_auc(g.assign(p=g[lab]))
                print(f"  {lab:14s} n={len(g)} pooled AUC {roc_auc_score(g.y, g[lab]):.3f}  within-site AUC {w:.3f}")
            f = lambda b, c: within_auc(b.assign(p=b[c]))  # noqa: E731
            lo, hi = boot(g, lambda b: f(b, "both") - f(b, "age+sex+FIQ"))
            print(f"  gain of adding rs-fMRI (within-site AUC): {f(g, 'both') - f(g, 'age+sex+FIQ'):+.3f} [{lo:+.3f},{hi:+.3f}]")
