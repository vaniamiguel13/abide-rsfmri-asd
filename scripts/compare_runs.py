"""Paired comparison of all ABIDE I runs against the reference (Schaefer-200+Tian, tangent+confounds).

CV: pooled out-of-fold AUC (mean probability over the 10 repeats) on the sessions common to all runs;
    difference vs reference with a paired subject-level bootstrap (same resampled subjects for both).
LSO: per-site AUCs from metrics.json; mean over sites and a Wilcoxon signed-rank test vs reference.
p-values Holm-corrected across runs. Writes reports/abide_paired_comparison.csv (aggregate only).
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.expanduser("~/abide-rsfmri-asd")
REF = "schaefer200tian32 | tangent+confounds"
B = 2000

runs = {}
for d in sorted(glob.glob(f"{ROOT}/data/derived/runs/*_abide_*")):
    rid = os.path.basename(d)
    name = re.sub(r"^\d{8}T\d{6}Z_abide_", "", rid)
    name = re.sub(r"_logreg_bp$", "", name)
    m = re.match(r"(.*?)_?asd_vs_tdc_(.*)", name)
    pre, feat = m.group(1), m.group(2).replace("-confounds", "+confounds")
    pre = pre.replace("_not_in_v2_sample", "").replace("_regqc_suspect", " regQC-excl")
    label = f"{pre or 'schaefer100(v1)'} | {feat}"
    met = json.load(open(f"{ROOT}/reports/runs/{rid}/metrics.json"))
    lso = {s: v["auc"] for s, v in met.get("leave_scanner_out", {}).items() if "auc" in v}
    runs[label] = (pd.read_csv(f"{d}/predictions.csv").set_index("session"), lso)

common = sorted(set.intersection(*[set(p.index) for p, _ in runs.values() if len(p) < 950]))
ref_p, ref_lso = runs[REF]
ref_p = ref_p.loc[common]
y = ref_p["y"].to_numpy()
subj = ref_p["subject_id"].to_numpy()
us = np.unique(subj)
rows_of = {s: np.flatnonzero(subj == s) for s in us}
rng = np.random.default_rng(0)
boots = [np.concatenate([rows_of[s] for s in rng.choice(us, len(us))]) for _ in range(B)]
boots = [b for b in boots if len(np.unique(y[b])) == 2]

def auc(p, idx=slice(None)):
    return roc_auc_score(y[idx], p[idx])

pr = ref_p["p_ASD"].to_numpy()
ref_boot = np.array([auc(pr, b) for b in boots])
out = []
for label, (p, lso) in runs.items():
    if not set(common) <= set(p.index):
        continue
    q = p.loc[common, "p_ASD"].to_numpy()
    a = auc(q)
    diff = np.array([auc(q, b) for b in boots]) - ref_boot
    p_cv = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())) if label != REF else np.nan
    sites = sorted(set(lso) & set(ref_lso))
    if lso and label != REF and len(sites) >= 5:
        dl = np.array([lso[s] - ref_lso[s] for s in sites])
        p_lso = wilcoxon(dl).pvalue if np.any(dl != 0) else 1.0
    else:
        p_lso = np.nan
    out.append(dict(config=label, n=len(common), cv_auc=round(a, 3),
                    d_vs_ref=round(a - auc(pr), 3),
                    d_ci95=f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]" if label != REF else "",
                    p_cv=p_cv,
                    lso_mean=round(np.mean(list(lso.values())), 3) if lso else np.nan,
                    lso_median=round(np.median(list(lso.values())), 3) if lso else np.nan,
                    p_lso=p_lso))
df = pd.DataFrame(out)

def holm(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); r = np.full_like(p, np.nan)
    idx = np.argsort(p[ok]); m = ok.sum(); adj = np.empty(m)
    run = 0
    for k, i in enumerate(idx):
        run = max(run, (m - k) * p[ok][i]); adj[i] = min(1, run)
    r[ok] = adj
    return r

df["p_cv_holm"] = holm(df["p_cv"]).round(4)
df["p_lso_holm"] = holm(df["p_lso"]).round(4)
df["p_cv"] = df["p_cv"].round(4); df["p_lso"] = df["p_lso"].round(4)
df = df.sort_values("cv_auc", ascending=False)
df.to_csv(f"{ROOT}/reports/abide_paired_comparison.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100); pd.set_option("display.max_colwidth", 60)
print(f"common sessions {len(common)}, subjects {len(us)}, bootstraps {len(boots)}")
print(df.to_string(index=False))
