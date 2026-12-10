"""IQ-matched subsample (sub-analysis). Pool = subjects of an existing run (post-QC). Within each
site, ASD and TDC are paired 1:1 on full-scale IQ by greedy nearest neighbour (closest pairs
first, no replacement) within a caliper of 0.5 SD of FIQ. A random control subsample draws, per
site, the same numbers of ASD and TDC from the subjects with FIQ, so the effect of IQ matching
can be separated from the effect of a smaller sample. Writes --exclude-sessions lists.

    python scripts/abide_iq_match.py <pool predictions.csv> <out_prefix> [--extra-exclude over18.txt]
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("pool"); ap.add_argument("out")
ap.add_argument("--extra-exclude", default=None)
ap.add_argument("--abide1", default="/home/vmiguel/Desktop/ABIDE/participants.tsv")
ap.add_argument("--abide2", default="/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

p1 = pd.read_csv(a.abide1, sep="\t", na_values=["n/a", "-9999"])
p2 = pd.read_csv(a.abide2, encoding="latin-1")
iq = pd.concat([pd.Series(p1["fiq"].to_numpy(float), index=p1["participant_id"]),
                pd.Series(pd.to_numeric(p2["FIQ"], errors="coerce").to_numpy(),
                          index="sub-" + p2["SUB_ID"].astype(str))])
iq = iq[~iq.index.duplicated()].where(lambda s: s > 0)

pool = pd.read_csv(a.pool)
subj = pool.groupby("subject_id").agg(y=("y", "first"), site=("scanner_manufacturer", "first"))
subj["fiq"] = iq.reindex(subj.index).to_numpy()
have = subj.dropna(subset=["fiq"])
cal = 0.5 * have["fiq"].std()

matched = []
for site, g in have.groupby("site"):
    asd, tdc = g[g.y == 1], g[g.y == 0]
    if asd.empty or tdc.empty:
        continue
    d = np.abs(asd["fiq"].to_numpy()[:, None] - tdc["fiq"].to_numpy()[None, :])
    pairs = sorted((d[i, j], i, j) for i in range(len(asd)) for j in range(len(tdc)) if d[i, j] <= cal)
    ua, ut = set(), set()
    for _, i, j in pairs:
        if i not in ua and j not in ut:
            ua.add(i); ut.add(j); matched += [asd.index[i], tdc.index[j]]
m = have.loc[matched]

rng = np.random.default_rng(a.seed)
rand = []
for site, g in m.groupby("site"):
    pool_site = have[have.site == site]
    for lab in (0, 1):
        k = int((g.y == lab).sum())
        cand = pool_site[pool_site.y == lab].index.to_numpy()
        rand += list(rng.choice(cand, size=k, replace=False))
r = have.loc[rand]


def report(name, df):
    x1, x0 = df.fiq[df.y == 1], df.fiq[df.y == 0]
    smd = (x1.mean() - x0.mean()) / np.sqrt((x1.var() + x0.var()) / 2)
    print(f"{name:8s} n={len(df):4d} (ASD {len(x1)}, TDC {len(x0)}, sites {df.site.nunique()})  "
          f"FIQ ASD {x1.mean():.1f} TDC {x0.mean():.1f}  SMD {smd:+.2f}")


report("pool", subj.dropna(subset=["fiq"]))
print(f"         ({subj.fiq.isna().sum()} pool subjects without FIQ; caliper {cal:.1f} points)")
report("matched", m)
report("random", r)

extra = set(open(a.extra_exclude).read().split()) if a.extra_exclude else set()
for name, keep in (("matched", set(m.index)), ("random", set(r.index))):
    drop = set(pool.loc[~pool["subject_id"].isin(keep), "session"]) | extra
    with open(f"{a.out}_{name}_exclude.txt", "w") as f:
        f.write("\n".join(sorted(drop)) + "\n")
    print(f"wrote {a.out}_{name}_exclude.txt ({len(drop)} sessions excluded)")
