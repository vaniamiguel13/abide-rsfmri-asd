"""Within-site 1:1 age matching of ASD and TDC subjects in the external test set (caliper 2 y),
then AUC on the matched subset. Removes any age difference between groups inside a site."""
import glob, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
sys.path.insert(0, "src")
from abidefc.ingestion_abide import read_participants
TAG = sys.argv[1] if len(sys.argv) > 1 else "prelim"
ages = pd.concat([read_participants("/home/vmiguel/Desktop/ABIDE/participants.tsv"),
                  read_participants("/data/datasets/vmiguel/ABIDE2/participants_merged.tsv")]).set_index("participant_id")["age"]
for f in ["confounds", "tangent-confounds", "fdres:tangent-confounds"]:
    t = pd.read_csv(sorted(glob.glob(f"data/derived/runs/*ext-ABIDE-II*_asd_vs_tdc_{f}_logreg_bp_{TAG}/predictions.csv"))[-1])
    t["age"] = t.subject_id.map(ages)
    subj = t.groupby("subject_id").agg(y=("y", "first"), age=("age", "first"), site=("scanner_manufacturer", "first"))
    keep = []
    for s, g in subj.groupby("site"):
        a = g[g.y == 1].sort_values("age"); c = g[g.y == 0].copy()
        for sid, r in a.iterrows():
            if c.empty: break
            d = (c.age - r.age).abs(); j = d.idxmin()
            if d[j] <= 2.0:
                keep += [sid, j]; c = c.drop(j)
    m = t[t.subject_id.isin(keep)]
    ms = subj.loc[keep]
    print(f"{f:26s} all AUC {roc_auc_score(t.y, t.p_ASD):.3f} | age-matched: {len(ms)//2} pairs, {len(m)} sessions, "
          f"age ASD {ms.age[ms.y==1].median():.1f} TDC {ms.age[ms.y==0].median():.1f} (MW p {mannwhitneyu(ms.age[ms.y==1], ms.age[ms.y==0]).pvalue:.2f}) "
          f"AUC {roc_auc_score(m.y, m.p_ASD):.3f}")
