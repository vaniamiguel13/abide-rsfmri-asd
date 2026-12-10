#!/usr/bin/env python3
"""Add one atlas to already-extracted ABIDE time-series files without touching them.

For every <src>/per_scan/<sub>[_run].npz, the C-PAC BOLD of that scan is re-read, the new atlas is
extracted with the same steps (src/abidefc/roi_extract.py) and a new file <out>/per_scan/<same
name>.npz is written with ALL the original keys plus ts_nobp__/ts_bp__/nvox__/n_empty_rois__<atlas>.
The new folder therefore has exactly the same scans, metadata and QC fields as the source, so runs on
the new atlas use the same sample as the old ones. Resumable: existing outputs are skipped.

    python scripts/abide_add_atlas.py --src /data/datasets/vmiguel/abide_ts_v2 \
        --cpac-dir ~/Desktop/ABIDE/RESULTS/output/pipeline_cpac-adni-ants-mean-best-for-csf \
        --out /data/datasets/vmiguel/abide_ts_difumo --atlas difumo256 --workers 6
"""

import argparse
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abidefc.roi_extract import extract  # noqa: E402


def job(args):
    src, cpac_dir, out_dir, atlas = args
    out = os.path.join(out_dir, "per_scan", os.path.basename(src))
    if os.path.exists(out):
        return out, "skip"
    try:
        z = np.load(src)
        old = {k: z[k] for k in z.files}
        sub, run = str(old["sub"]), str(old["run"])
        stem = os.path.join(cpac_dir, sub, "ses-1", "func", f"{sub}_ses-1_task-rest{run}")
        bold = stem + "_space-MNI152NLin6ASym_desc-preproc_bold.nii.gz"
        if not os.path.exists(bold):
            return out, "error: BOLD not found"
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            t = os.path.join(tmp, "x.npz")
            status = extract(bold, stem + "_desc-confounds_timeseries.1D", stem + "_motion.tsv",
                             float(old["TR"]), t, atlases=[atlas])
            if status != "ok":
                return out, status
            new = np.load(t)
            if int(new["n_vols"]) != int(old["n_vols"]):
                return out, "error: number of volumes differs from the source file"
            add = {k: new[k] for k in new.files if k.endswith(f"__{atlas}")}
        old["atlases"] = np.array(list(old["atlases"]) + [atlas])
        part = os.path.join(os.path.dirname(out), "." + os.path.basename(out) + ".part")  # not matched by sub-*.npz
        with open(part, "wb") as fh:
            np.savez_compressed(fh, **old, **add)
        os.replace(part, out)                           # no half-written file if killed
        return out, "ok"
    except Exception as e:
        return out, f"error {type(e).__name__}: {str(e)[:200]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="existing extraction folder (with per_scan/)")
    ap.add_argument("--cpac-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--atlas", required=True, help="name in abidefc.roi_extract.ATLASES")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N scans (testing)")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.out):
        sys.exit("--out must differ from --src (source files are never overwritten)")
    os.makedirs(os.path.join(a.out, "per_scan"), exist_ok=True)
    files = sorted(str(f) for f in Path(a.src, "per_scan").glob("sub-*.npz"))
    if a.limit:
        files = files[:a.limit]
    print(len(files), "scans", flush=True)
    t0, n_err = time.time(), 0
    with Pool(a.workers) as pool, open(os.path.join(a.out, "extract_log.tsv"), "a") as log:
        for i, (out, status) in enumerate(pool.imap_unordered(
                job, [(f, a.cpac_dir, a.out, a.atlas) for f in files]), 1):
            log.write(f"{os.path.basename(out)}\t{status}\n")
            log.flush()
            n_err += status not in ("ok", "skip")
            if i % 50 == 0 or i == len(files):
                el = time.time() - t0
                print(f"{i}/{len(files)} done ({n_err} errors), {el / 60:.1f} min, "
                      f"eta {el / i * (len(files) - i) / 60:.0f} min", flush=True)
    print("FINISHED", len(files) - n_err, "ok", n_err, "errors", flush=True)


if __name__ == "__main__":
    main()
