"""External ABIDE I -> II test: AUC by age band and inside / outside the training age range."""
import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from abidefc.ingestion_abide import read_participants  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "prelim"
p1 = read_participants("/home/vmiguel/Desktop/ABIDE/participants.tsv")
p2 = read_participants("/data/datasets/vmiguel/ABIDE2/participants_merged.tsv")
ages = pd.concat([p1, p2]).set_index("participant_id")["age"]


def auc(g):
    return roc_auc_score(g.y, g.p_ASD) if g.y.nunique() == 2 else np.nan


ref = sorted(glob.glob("data/derived/runs/*_abide_schaefer200tian32_asd_vs_tdc_tangent-confounds_logreg_bp/predictions.csv"))[0]
tr = pd.read_csv(ref)
tr["age"] = tr.subject_id.map(ages)
q = np.percentile(tr.age, [2.5, 5, 25, 50, 75, 95, 97.5])
print("ABIDE I training ages, percentiles 2.5/5/25/50/75/95/97.5:", q.round(1))
bins, lab = [0, 8, 12, 18, 30, 100], ["<8", "8-12", "12-18", "18-30", ">30"]
tr["band"] = pd.cut(tr.age, bins, labels=lab, right=False)
print("training sessions by band (n, ASD):",
      {b: (len(g), int(g.y.sum())) for b, g in tr.groupby("band", observed=False)})

for f in ["confounds", "tangent-confounds", "fdres:tangent-confounds"]:
    d = sorted(glob.glob(f"data/derived/runs/*ext-ABIDE-II*_asd_vs_tdc_{f}_logreg_bp_{TAG}/predictions.csv"))[-1]
    t = pd.read_csv(d)
    t["age"] = t.subject_id.map(ages)
    t["band"] = pd.cut(t.age, bins, labels=lab, right=False)
    print(f"\n== {f}: all AUC {auc(t):.3f} (n {len(t)})")
    for b, g in t.groupby("band", observed=False):
        print(f"  {b:6s} n {len(g):4d} ASD {int(g.y.sum()):3d}  AUC {auc(g):.3f}")
    inside = t.age.between(q[1], q[5])
    print(f"  inside train 5-95th pct ({q[1]:.1f}-{q[5]:.1f} y): n {inside.sum()} AUC {auc(t[inside]):.3f}"
          f" | outside n {(~inside).sum()} AUC {auc(t[~inside]):.3f}")
    if f == "tangent-confounds":
        print("  ASD vs TDC age inside each test site (median, Mann-Whitney p):")
        for s, g in t.groupby("scanner_manufacturer"):
            a, c = g.age[g.y == 1], g.age[g.y == 0]
            print(f"    {s:12s} ASD {a.median():5.1f}  TDC {c.median():5.1f}  p {mannwhitneyu(a, c).pvalue:.2g}  AUC {auc(g):.2f}")
