"""Priority 1 check, LSO only: does re-centring every member reduce the site spread of sens/spec? All 28 sites.

Threshold: p >= 0.5, or 'global' = the cut-off with equal sens and spec on the pooled subjects of the OTHER sites.
Abandon if the per-site LSO AUC < 0.774 or the spread / min(sens, spec) is no better than the current fusion.
First session per subject for sens/spec; all sessions for the per-site AUC. Usage: python scripts/recentre_eval.py"""
import numpy as np
from sklearn.metrics import roc_auc_score

from threshold_diag import M, O, describe, table

N = "rtangent-confoundsnosite_logreg_bp_u18rtns"
NEW = {"S200rt": f"schaefer200tian32{O}{N}", "S400rt": f"schaefer400tian32{O}{N}", "DiFuMort": f"difumo256{O}{N}"}
SETS = {"current 4-way+MIL": list(M), "current rtangent alone": ["rtangent"],
        "re-centred: 3 ridge + MIL": [*NEW, "MIL"], "re-centred: 3 ridge": list(NEW), "S200rt no site": ["S200rt"], "S400rt no site": ["S400rt"], "DiFuMort no site": ["DiFuMort"], "rtangent (site) + S400rt + DiFuMort + MIL": ["rtangent", "S400rt", "DiFuMort", "MIL"]}


def cut(y, p):
    t = np.unique(p)
    return t[np.argmin([abs((p[y == 1] >= v).mean() - (p[y == 0] < v).mean()) for v in t])]


avail = dict(M)
for k, c in NEW.items():
    try:
        table({k: c}, "", "lso_predictions.csv")
        avail[k] = c
    except IndexError:
        print(f"{k}: not finished")
a = table(avail, "", "lso_predictions.csv")
s = a.groupby("subject_id", as_index=False).first()
cv = table(avail, "", "predictions.csv")
base, rng = {}, np.random.default_rng(1)
for name, cols in SETS.items():
    if not set(cols) <= set(avail):
        continue
    a["p"], s["p"] = a[cols].mean(axis=1), s[cols].mean(axis=1)
    auc = np.mean([roc_auc_score(g.y, g.p) for _, g in a.groupby("site") if g.y.nunique() == 2])
    print(f"\n{name}: LSO per-site AUC {auc:.3f}, pooled {roc_auc_score(a.y, a.p):.3f}, CV {roc_auc_score(cv.y, cv[cols].mean(axis=1)):.3f}, "
          f"drift {describe(s, 'p')[1]:.2f}")
    for rule in ("0.5", "global"):
        r = []
        for site, g in s.groupby("site"):
            if g.y.nunique() < 2:
                continue
            o = s[s.site != site]
            t = 0.5 if rule == "0.5" else cut(o.y.to_numpy(), o.p.to_numpy())
            r.append(((g.p[g.y == 1] >= t).mean(), (g.p[g.y == 0] < t).mean(), min(g.y.sum(), (1 - g.y).sum())))
        r = np.array(r)
        big, sc = r[:, 2] >= 10, r[:, :2].min(1)
        line = (f"  threshold {rule:6s} sens {r[:, 0].mean():.3f} spec {r[:, 1].mean():.3f}  SD over sites {r[:, 0].std(ddof=1):.3f}/{r[:, 1].std(ddof=1):.3f} "
                f"(sites >= 10 per class: {r[big, 0].std(ddof=1):.3f}/{r[big, 1].std(ddof=1):.3f})  min {sc.mean():.3f} worst quarter {np.sort(sc)[:len(sc) // 4].mean():.3f} "
                f"|sens-spec| {abs(r[:, 0] - r[:, 1]).mean():.3f}")
        if rule not in base:
            base[rule] = sc
        d = sc - base["0.5"]
        lo, hi = np.percentile(d[rng.integers(0, len(d), (5000, len(d)))].mean(1), [2.5, 97.5])
        print(line + f" | min vs current at 0.5 {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")
