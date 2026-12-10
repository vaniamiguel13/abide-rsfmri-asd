"""Pre-compute, for every training split used by run_experiment.py, an extra-ventricular CSF ROI
whose mask comes from the TRAINING subjects of that split only.

Mask of a split: candidate CSF voxels (outside the lateral ventricles) that have signal and are CSF
in the subject's own FAST segmentation for at least `thr` of the training subjects. Each session
(train or test) then gets the mean series over that mask. Every session's voxel file is read once
and all split masks are applied in one matrix product, so this is exact but cheap.

Splits reproduced exactly as in evaluation.py: StratifiedGroupKFold(n_splits, shuffle=True,
random_state=seed + r) for r in range(repeats), plus leave-site-out (skipping sites without both
classes). Each split is keyed by the SHA-1 of its sorted training sessions; the feature
CSFExtraROI looks its training set up and fails loudly if the split was not pre-computed.

    python scripts/csf_fold_rois.py --abide-dir /data/datasets/vmiguel/abide_ts_v5 \
        --exclude-sessions /data/datasets/vmiguel/abide_ts_v5/not_in_v2_sample.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abidefc.ingestion_abide import build_abide_manifest  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402


def split_key(sessions) -> str:
    return hashlib.sha1("\n".join(sorted(map(str, sessions))).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abide-dir", type=Path, required=True)
    ap.add_argument("--abide-participants", type=Path, default=Path.home() / "Desktop/ABIDE/participants.tsv")
    ap.add_argument("--task", default="asd_vs_tdc")
    ap.add_argument("--exclude-sessions", type=Path, default=None)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()

    manifest, _ = build_abide_manifest(a.abide_dir, a.abide_participants)
    task = TASKS[a.task]
    idx, y = select(manifest, task)
    if a.exclude_sessions:
        drop = set(a.exclude_sessions.read_text().split())
        keep = ~manifest["session"].iloc[idx].isin(drop).to_numpy()
        idx, y = idx[keep], y[keep]
    meta = manifest.iloc[idx].reset_index(drop=True)
    sessions = meta["session"].to_numpy()
    groups = meta["subject_id"].to_numpy()
    print(f"{len(meta)} sessions", flush=True)

    splits = []
    for r in range(a.repeats):
        sp = StratifiedGroupKFold(n_splits=a.splits, shuffle=True, random_state=a.seed + r)
        splits += [("cv", tr) for tr, _ in sp.split(np.zeros(len(y)), y, groups)]
    sites = meta["scanner_manufacturer"].to_numpy()
    for s in sorted(set(sites)):
        te = sites == s
        if len(np.unique(y[te])) == len(task.classes):
            splits.append(("lso", np.flatnonzero(~te)))

    B = []
    for p in meta["npz"]:
        z = np.load(p)
        B.append(z["csfx_csf"] & z["csfx_valid"])
    B = np.stack(B)                                                  # sessions x candidates
    masks, keys = [], []
    for kind, tr in splits:
        masks.append(B[tr].mean(axis=0) >= a.thr)
        keys.append(split_key(sessions[tr]))
    masks = np.stack(masks)
    print(f"{len(splits)} splits | mask size min/median/max: {masks.sum(1).min()}/{int(np.median(masks.sum(1)))}/{masks.sum(1).max()} voxels",
          flush=True)

    vox_dir = a.abide_dir / "csf_voxels"
    rois = {k: {} for k in keys}
    t0 = time.time()
    for i, (sess, p) in enumerate(zip(sessions, meta["npz"])):
        X = np.load(vox_dir / (Path(p).stem + ".npy")).astype(np.float32)   # candidates x time
        ok = np.load(p)["csfx_valid"]
        W = (masks & ok).astype(np.float32)
        n = W.sum(axis=1, keepdims=True)
        R = (W @ X) / np.maximum(n, 1)                               # splits x time
        R[n[:, 0] == 0] = 0.0
        for k, row in zip(keys, R):
            rois[k][sess] = row
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(sessions)} sessions, {(time.time() - t0) / 60:.1f} min", flush=True)
    out = a.abide_dir / f"csf_fold_rois_{a.task}_thr{int(a.thr * 100)}.npy"
    np.save(out, {"rois": rois, "thr": a.thr, "n_splits": len(splits),
                  "mask_sizes": dict(zip(keys, masks.sum(1).tolist()))}, allow_pickle=True)
    print("->", out, flush=True)


if __name__ == "__main__":
    main()
