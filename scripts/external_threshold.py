"""One-off external test of the operating point (2026-12-22). First session per subject.

Threshold = equal sens/spec on LSO predictions of the TRAINING cohort's sites, then applied unchanged to the other cohort.
  'pooled LSO': the 28-site LSO restricted to the training cohort's sites (residual leak: those models saw the other cohort).
  'cohort LSO': LSO run inside the training cohort only (scripts/cohort_lso_u18.sh, tag u18coh): leak-free.
rtangent S200 external AUCs were already known before this test; only the sens/spec at these thresholds is new.
Usage: PYTHONPATH=scripts python scripts/external_threshold.py"""
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from threshold_diag import M, table


def cut(y, p):  # same rule as recentre_eval.cut; copied because importing that module runs it
    t = np.unique(p)
    return t[np.argmin([abs((p[y == 1] >= v).mean() - (p[y == 0] < v).mean()) for v in t])]


def cohort_lso(cohort, cols):
    """Mean p_ASD of the members' within-cohort LSO, first session per subject; None if a member has not finished."""
    ps = []
    for k in cols:
        f = sorted(glob.glob(f"data/derived/runs/*_abide_{cohort}_{M[k].rsplit('_', 1)[0]}_u18coh/lso_predictions.csv"))
        if not f:
            return None
        ps.append(pd.read_csv(f[-1]).set_index("session").sort_index())
    d = ps[0][["subject_id", "scanner_manufacturer", "y"]].assign(p=np.mean([q.loc[ps[0].index, "p_ASD"] for q in ps], axis=0))
    assert len(set(map(len, ps))) == 1, "members cover different sessions"
    return first(d)


first = lambda d: d.groupby("subject_id", as_index=False).first()
mins, rng = {}, np.random.default_rng(1)
lso = first(table(M, "", "lso_predictions.csv"))
for name, cols in {"rtangent S200": ["rtangent"], "4-way+MIL": list(M)}.items():
    lso["p"] = lso[cols].mean(axis=1)
    print(f"\n{name}")
    for test, pre, train in (("I->II", "ext-ABIDE-II_", "ABIDE-I"), ("II->I", "ext-ABIDE-I_", "ABIDE-II")):
        tr = lso[lso.site.str.startswith("II-") == (train == "ABIDE-II")]
        e = first(table(M, pre, "predictions.csv"))
        e["p"] = e[cols].mean(axis=1)
        rules = {"0.5": 0.5, "pooled LSO": cut(tr.y.to_numpy(), tr.p.to_numpy())}
        c = cohort_lso(train, cols)
        if c is None:
            print(f"  {test}: within-cohort LSO not finished")
        else:
            rules["cohort LSO"] = cut(c.y.to_numpy(), c.p.to_numpy())
            if train == "ABIDE-II":  # stability check: the II threshold without its largest site (KKI, 25% ASD)
                k = c[c.scanner_manufacturer != "II-KKI_1"]
                rules["cohort no KKI"] = cut(k.y.to_numpy(), k.p.to_numpy())
        for rule, t in rules.items():
            r = np.array([((g.p[g.y == 1] >= t).mean(), (g.p[g.y == 0] < t).mean()) for _, g in e.groupby("site") if g.y.nunique() == 2])
            print(f"  {test} AUC {roc_auc_score(e.y, e.p):.3f} threshold {rule:10s} t={t:.3f}  pooled sens {(e.p[e.y == 1] >= t).mean():.3f} "
                  f"spec {(e.p[e.y == 0] < t).mean():.3f} | per site ({len(r)}) sens {r[:, 0].mean():.3f} spec {r[:, 1].mean():.3f} "
                  f"min {r.min(1).mean():.3f} |sens-spec| {abs(r[:, 0] - r[:, 1]).mean():.3f}")
            mins[name, test, rule] = r.min(1)
print("\nPer-site min(sens, spec): rtangent S200 at its leak-free threshold minus 4-way+MIL (bootstrap over sites, 5000)")
for test in ("I->II", "II->I"):
    for rule in ("0.5", "cohort LSO"):
        a, b = mins.get(("rtangent S200", test, "cohort LSO")), mins.get(("4-way+MIL", test, rule))
        if a is None or b is None:
            continue
        d = a - b
        lo, hi = np.percentile(d[rng.integers(0, len(d), (5000, len(d)))].mean(1), [2.5, 97.5])
        print(f"  {test} vs fusion at {rule:10s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
