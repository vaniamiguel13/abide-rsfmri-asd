"""One-off external test of the operating point (requested 2026-12-22). First session per subject.

Threshold = equal sens/spec on the LSO predictions of the TRAINING cohort's sites only (I->II: ABIDE I sites; II->I: ABIDE II
sites), then applied unchanged to the other cohort. Residual leak: those LSO models were trained on the other 27 sites, both cohorts.
rtangent S200 external AUCs were already known before this test; only the sens/spec at this threshold is new.
Usage: PYTHONPATH=scripts python scripts/external_threshold.py"""
import numpy as np
from sklearn.metrics import roc_auc_score

from threshold_diag import M, table



def cut(y, p):  # same rule as recentre_eval.cut; copied because importing that module runs it
    t = np.unique(p)
    return t[np.argmin([abs((p[y == 1] >= v).mean() - (p[y == 0] < v).mean()) for v in t])]


first = lambda d: d.groupby("subject_id", as_index=False).first()
mins, rng = {}, np.random.default_rng(1)
lso = first(table(M, "", "lso_predictions.csv"))
for name, cols in {"rtangent S200": ["rtangent"], "4-way+MIL": list(M)}.items():
    lso["p"] = lso[cols].mean(axis=1)
    print(f"\n{name}")
    for test, pre, train_is_I in (("I->II", "ext-ABIDE-II_", True), ("II->I", "ext-ABIDE-I_", False)):
        tr = lso[~lso.site.str.startswith("II-") == train_is_I]
        e = first(table(M, pre, "predictions.csv"))
        e["p"] = e[cols].mean(axis=1)
        for rule, t in (("0.5", 0.5), ("cohort LSO", cut(tr.y.to_numpy(), tr.p.to_numpy()))):
            r = np.array([((g.p[g.y == 1] >= t).mean(), (g.p[g.y == 0] < t).mean()) for _, g in e.groupby("site") if g.y.nunique() == 2])
            print(f"  {test} AUC {roc_auc_score(e.y, e.p):.3f} threshold {rule:10s} t={t:.3f}  pooled sens {(e.p[e.y == 1] >= t).mean():.3f} "
                  f"spec {(e.p[e.y == 0] < t).mean():.3f} | per site ({len(r)}) sens {r[:, 0].mean():.3f} spec {r[:, 1].mean():.3f} "
                  f"min {r.min(1).mean():.3f} |sens-spec| {abs(r[:, 0] - r[:, 1]).mean():.3f}")
            mins[name, test, rule] = r.min(1)
print("\nPer-site min(sens, spec): rtangent S200 at cohort-LSO threshold minus 4-way+MIL (bootstrap over sites, 5000)")
for test in ("I->II", "II->I"):
    for rule in ("0.5", "cohort LSO"):
        d = mins["rtangent S200", test, "cohort LSO"] - mins["4-way+MIL", test, rule]
        lo, hi = np.percentile(d[rng.integers(0, len(d), (5000, len(d)))].mean(1), [2.5, 97.5])
        print(f"  {test} vs fusion at {rule:10s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
