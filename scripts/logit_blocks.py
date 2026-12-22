"""Which feature block moves whole sites? S200 ridge refit once per external direction (seed 0); the logit is split into
connectivity, age, mean FD, sex and site one-hot parts. Offsets are class-balanced site means. No ids printed."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from abidefc.evaluation import _fit, _fold_features, make_model  # noqa: E402
from abidefc.ingestion_abide import load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402

D = "/data/datasets/vmiguel/"
ds = load_abide_cohorts([D + "abide_ts_v2", D + "abide2_ts_v2"], [os.path.expanduser("~/Desktop/ABIDE/participants.tsv"), D + "ABIDE2/participants_merged.tsv"],
                        ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
k = ~ds.manifest["session"].iloc[idx].isin(set(open(D + "regqc_lists/over18.txt").read().split())).to_numpy()
idx, y = idx[k], np.asarray(y[k])
meta, series = ds.manifest.iloc[idx].reset_index(drop=True), [ds.timeseries[i] for i in idx]
ii = meta.scanner_manufacturer.str.startswith("II-").to_numpy()
tr, te = (np.flatnonzero(~ii), np.flatnonzero(ii)) if sys.argv[1] == "II" else (np.flatnonzero(ii), np.flatnonzero(~ii))
A, B = _fold_features(series, meta, tr, te, "tangent+confounds", 0, 3.0)
m = _fit(make_model("logreg", 0), A, y[tr], meta.subject_id.to_numpy()[tr]).best_estimator_
C, sc = m[-1].coef_[0] * m[0].transform(B), meta.scanner_manufacturer.to_numpy()
nc = A.shape[1] - 3 - len(set(sc[tr]))
parts = pd.DataFrame({"connectivity": C[:, :nc].sum(1), "age": C[:, nc], "FD": C[:, nc + 1], "sex": C[:, nc + 2], "site": C[:, nc + 3:].sum(1)})
assert np.allclose(parts.sum(axis=1) + m[-1].intercept_[0], m.decision_function(B), atol=1e-3)
parts["total"], parts["y"], parts["s"] = parts.sum(axis=1), y[te], sc[te]
g = parts.groupby(["s", "y"]).agg(["mean", "size"])
ok = parts.groupby("s").y.agg(lambda v: min(v.sum(), (1 - v).sum()) >= 5)
o = parts[parts.s.isin(ok.index[ok])].groupby(["s", "y"]).mean().groupby("s").mean()
v = parts.groupby(["s", "y"]).total.transform(lambda q: q - q.mean()).std()
print(f"## test ABIDE-{sys.argv[1]}: intercept {m[-1].intercept_[0]:+.2f}, within-class SD of the logit {v:.2f}, {len(o)} sites")
for c in ["connectivity", "age", "FD", "sex", "site", "total"]:
    print(f"  {c:13s} mean offset {o[c].mean():+.2f}  SD over sites {o[c].std():.2f}  share of the site variance {np.cov(o[c], o.total)[0, 1] / o.total.var():.0%}")
