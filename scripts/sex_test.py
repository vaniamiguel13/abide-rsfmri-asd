"""Formal test of the girls' lower sensitivity (4-way+MIL, one session per subject, p >= 0.5). Exploratory, post hoc.

Is it a discrimination difference (within-site AUC, girls - boys) or a score shift (the whole logit lower in girls)?
Shift: OLS of logit(p) on female + diagnosis + age + site fixed effects, HC3 SE; female x diagnosis tests unequal separation.
CIs for AUC/sens/spec differences: 1000 bootstraps stratified by site and diagnosis (clinical_eval.boot). Aggregates only.
Usage: PYTHONPATH=scripts python scripts/sex_test.py > reports/clinical_eval/sex_test.txt"""
import numpy as np
import statsmodels.formula.api as smf

from clinical_eval import boot, load, logit, pheno, se_sp, within_auc

ph = pheno()
for name, prefix, fname in (("LSO", "", "lso_predictions.csv"), ("I->II", "ext-ABIDE-II_", "predictions.csv"),
                            ("II->I", "ext-ABIDE-I_", "predictions.csv")):
    print(f"\n##### {name}")
    s = load(prefix, fname)
    s = s.join(ph, on=s.subject_id.str.replace("sub-", "").astype(int).rename("k")).dropna(subset=["sex", "age"])
    s["female"], s["z"], s["pos"] = (s.sex == 2).astype(int), logit(s.p), s.p >= 0.5

    def diffs(b):
        f, m = b[b.female == 1], b[b.female == 0]
        return [within_auc(f) - within_auc(m), *np.subtract(se_sp(f.y.to_numpy(), f.pos.to_numpy()), se_sp(m.y.to_numpy(), m.pos.to_numpy()))]

    d, (lo, hi) = diffs(s), boot(s, diffs)
    for k, lab in enumerate(("within-site AUC", "sensitivity", "specificity")):
        print(f"  girls - boys {lab:16s} {d[k]:+.3f} [{lo[k]:+.3f}, {hi[k]:+.3f}]")
    for form in ("z ~ female + y + age + C(site)", "z ~ female * y + age + C(site)"):
        r = smf.ols(form, s).fit(cov_type="HC3")
        for t in [t for t in r.params.index if "female" in t]:
            c = r.conf_int().loc[t]
            print(f"  {form:32s} {t:9s} {r.params[t]:+.3f} logit [{c[0]:+.3f}, {c[1]:+.3f}] p={r.pvalues[t]:.3f}")
