#!/usr/bin/env python3
"""Extract Schaefer-100 ROI time series from the ABIDE C-PAC outputs (local on scorpion).

Steps in src/abidefc/roi_extract.py. The TR is read from the
raw BIDS NIfTI header because the C-PAC sidecars do not carry it. Resumable: scans whose
output exists are skipped.

    python scripts/abide_extract_ts.py --cpac-dir ~/Desktop/ABIDE/RESULTS/output/pipeline_cpac-adni-ants-mean-best-for-csf \
        --bids-dir ~/Desktop/ABIDE/bids --out /data/datasets/vmiguel/abide_ts --workers 24
"""

import argparse
import csv
import glob
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abidefc.roi_extract import extract  # noqa: E402


def raw_tr(bids_dir, sub, run):
    """run is the C-PAC tag between task-rest and _space (ABIDE I: '' or '_run-N'; ABIDE II also
    '_run-N_acq-X'). BIDS may order the entities differently, so match on the set of entities."""
    import nibabel as nib
    pats = [f"{bids_dir}/{sub}/func/{sub}_task-rest{run}_bold.nii*",
            f"{bids_dir}/{sub}/ses-1/func/{sub}_ses-1_task-rest{run}_bold.nii*"]
    f = [x for p in pats for x in sorted(glob.glob(p))]
    if not f:
        want = set(run.strip("_").split("_")) - {""}
        cand = sorted(glob.glob(f"{bids_dir}/{sub}/**/{sub}_*task-rest*_bold.nii*", recursive=True))
        f = [x for x in cand
             if set(os.path.basename(x).split("_task-rest")[1].split("_bold")[0].strip("_").split("_")) - {""} == want]
    if f:
        hdr = nib.load(f[0]).header
        tr = float(hdr.get_zooms()[3])
        unit = hdr.get_xyzt_units()[1]
        if unit == "msec" or tr > 50:
            tr /= 1000.0
        return tr
    return float("nan")


def job(args):
    bold, bids_dir, out_dir, atlases, csf, vent, csfvox = args
    m = re.search(r"(sub-\d+)_ses-1_task-rest(.*?)_space", os.path.basename(bold))
    sub, run = m.group(1), m.group(2) or ""
    out = os.path.join(out_dir, "per_scan", f"{sub}{run}.npz")
    if os.path.exists(out):
        return out, "skip", None
    stem = bold.split("_space-MNI152NLin6ASym")[0]
    tr = raw_tr(bids_dir, sub, run)
    if not tr == tr:
        return out, "error: TR not found", None
    try:
        anat = os.path.join(os.path.dirname(os.path.dirname(bold)), "anat",
                            f"{sub}_ses-1_space-MNI152NLin6ASym_label-CSF_mask.nii.gz")
        status = extract(bold, stem + "_desc-confounds_timeseries.1D", stem + "_motion.tsv", tr, out,
                         atlases=atlases, csf_mask_path=anat if (csf or vent or csfvox) else None,
                         ventricle_voxels=vent,
                         csf_voxels_npy=os.path.join(out_dir, "csf_voxels", f"{sub}{run}.npy") if csfvox else None,
                         sub=sub, run=run)
    except Exception as e:
        status = f"error {type(e).__name__}: {str(e)[:200]}"
    return out, status, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpac-dir", required=True)
    ap.add_argument("--bids-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--csf", action="store_true", help="also save CSF-regressed series (ts_bp_csf__*)")
    ap.add_argument("--ventricle-voxels", action="store_true", help="save lateral-ventricle voxel series (no CSF regression)")
    ap.add_argument("--csf-voxels", action="store_true", help="save extra-ventricular CSF candidate voxel series (float16 .npy)")
    ap.add_argument("--done-log", default=None,
                    help="C-PAC processing_log.txt: only extract subjects with an 'OK <id>' line "
                         "(lets extraction run while C-PAC is still writing other subjects)")
    ap.add_argument("--atlases", default="schaefer100",
                    help="comma-separated names from abidefc.roi_extract.ATLASES")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "per_scan"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "csf_voxels"), exist_ok=True)
    bolds = sorted(glob.glob(os.path.join(a.cpac_dir, "sub-*", "ses-1", "func",
                                          "*_space-MNI152NLin6ASym_desc-preproc_bold.nii.gz")))
    if a.done_log:
        done = {f"sub-{ln.split()[1]}" for ln in open(a.done_log) if ln.startswith("OK ")}
        bolds = [b for b in bolds if os.path.basename(b).split("_")[0] in done]
        print(len(done), "subjects finished by C-PAC", flush=True)
    print(len(bolds), "scans", flush=True)
    t0, n_err = time.time(), 0
    with Pool(a.workers) as pool, open(os.path.join(a.out, "extract_log.tsv"), "a") as log:
        for i, (out, status, tr) in enumerate(pool.imap_unordered(job, [(b, a.bids_dir, a.out, a.atlases.split(","), a.csf, a.ventricle_voxels, a.csf_voxels) for b in bolds]), 1):
            log.write(f"{os.path.basename(out)}\t{status}\t{tr}\n")
            log.flush()
            n_err += status not in ("ok", "skip")
            if i % 50 == 0 or i == len(bolds):
                el = time.time() - t0
                print(f"{i}/{len(bolds)} done ({n_err} errors), {el / 60:.1f} min, "
                      f"eta {el / i * (len(bolds) - i) / 60:.0f} min", flush=True)
    print("FINISHED", len(bolds) - n_err, "ok", n_err, "errors", flush=True)


if __name__ == "__main__":
    main()
