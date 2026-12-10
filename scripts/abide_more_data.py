"""Does adding the other cohort to training help? Paired per-site comparison of held-out-site AUCs.
ABIDE I sites:  LSO trained on other ABIDE I sites            vs  other ABIDE I sites + all ABIDE II
ABIDE II sites: trained on all ABIDE I (external test)        vs  all ABIDE I + other ABIDE II sites
                trained on other ABIDE II sites (II alone)     vs  all ABIDE I + other ABIDE II sites"""
import glob, json, sys
import numpy as np
from scipy.stats import wilcoxon
TAG = sys.argv[1] if len(sys.argv) > 1 else "prelim"
def load(pat):
    """Latest run matching pat; for CV runs only those with leave-site-out results count
    (skips e.g. the 1-repeat permutation run of the same configuration)."""
    ms = [json.load(open(d + "/metrics.json")) for d in sorted(glob.glob(f"reports/runs/{pat}"))]
    ms = [m for m in ms if "external" in m or "leave_scanner_out" in m]
    if not ms: sys.exit(f"missing {pat}")
    return ms[-1]
lso = lambda m: {k: v["auc"] for k, v in m["leave_scanner_out"].items() if "auc" in v}
a1 = lso(load("*_abide_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp"))
pooled = load(f"*_abide_ABIDE-I+ABIDE-II_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp_{TAG}")
pl = lso(pooled)
ext = {k: v["auc"] for k, v in load(f"*ext-ABIDE-II_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp_{TAG}")["per_test_site"].items() if "auc" in v}
a2 = lso(load(f"*_abide_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp_{TAG}"))
print(f"pooled I+II CV: pooled AUC {pooled['pooled']['auc']:.3f}, per-repeat {pooled['across_repeats']['auc']['mean']:.3f} +- {pooled['across_repeats']['auc']['sd']:.3f}")
def cmp(name, base, new):
    s = sorted(set(base) & set(new)); b = np.array([base[k] for k in s]); n = np.array([new[k] for k in s])
    d = n - b
    print(f"{name}: {len(s)} sites | before {b.mean():.3f} (median {np.median(b):.3f}) -> after {n.mean():.3f} (median {np.median(n):.3f}) "
          f"| diff mean {d.mean():+.3f}, sites improved {int((d > 0).sum())}/{len(s)}, Wilcoxon p {wilcoxon(d).pvalue:.3f}")
cmp("ABIDE I sites,  +ABIDE II in training          ", a1, pl)
cmp("ABIDE II sites, +other ABIDE II sites (vs I only)", ext, pl)
cmp("ABIDE II sites, +ABIDE I (vs other II only)     ", a2, pl)
