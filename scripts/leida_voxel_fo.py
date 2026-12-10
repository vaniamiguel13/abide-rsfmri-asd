"""Fractional occupancy of the voxel-level LEiDA modes (10 mm voxels incl. the ventricles; the
centroids of ~/hopf/model_inputs.mat, K = 2..20) for every ABIDE scan, from the per-TR labels in
~/hopf/leida_labels.npz. Output: one row per session (participant_id + run, as in the
ingestion manifest) with fo_K{k}c{c} columns. No diagnosis is used here.

    python leida_voxel_fo.py <leida_labels.npz> <model_inputs.mat> <out.csv>
"""
import re
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

lab_file, mat_file, out = sys.argv[1:4]
Z = np.load(lab_file, allow_pickle=True)          # our own file (names, tr, labels: T x nK int8)
rangeK = list(np.atleast_1d(sio.loadmat(mat_file, squeeze_me=True)["rangeK"]).astype(int))
rows = []
for name, lab in zip(Z["names"], Z["labels"]):
    m = re.match(r"(sub-[^_]+)(?:_ses-[^_]+)?(?:_task-[^_]+)?(_run-\d+)?", str(name))
    sess = m.group(1) + (m.group(2) or "")
    lab = np.asarray(lab)
    r = {"session": sess, "n_tr": lab.shape[0]}
    for j, k in enumerate(rangeK):
        fo = np.bincount(lab[:, j].astype(int), minlength=k)[:k] / lab.shape[0]
        r.update({f"fo_K{k}c{c + 1}": fo[c] for c in range(k)})
    rows.append(r)
df = pd.DataFrame(rows)
print(f"{len(df)} scans, {df.session.nunique()} sessions, {df.shape[1] - 2} FO features; "
      f"example names: {list(Z['names'][:2])} -> {list(df.session[:2])}")
df.drop_duplicates("session").to_csv(out, index=False)
