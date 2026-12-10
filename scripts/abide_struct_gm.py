"""Regional grey-matter volume from the C-PAC anatomical outputs (no new segmentation).
For each subject: the MNI atlas (Schaefer200 + Tian32 + 27 cerebellar lobules) is brought into
the subject's native T1 space with C-PAC's own MNI->T1w composite transform (genericLabel
interpolation), and the native GM probability map is summed inside every label (mm^3).
TIV = sum of GM + WM + CSF probabilities. One CSV row per subject.

    python struct_gm.py <cpac_dir> <atlas.nii.gz> <out.csv> [--workers N]
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

N_LAB = 259


def one(args):
    anat, atlas_path, cache = args
    sub = os.path.basename(os.path.dirname(os.path.dirname(anat)))
    done = os.path.join(cache, f"{sub}.json")
    if os.path.exists(done):
        return pd.read_json(done, typ="series").to_dict(), "ok"
    import ants
    import nibabel as nib
    p = lambda s: os.path.join(anat, f"{sub}_ses-1_{s}.nii.gz")
    try:
        t1 = ants.image_read(p("desc-preproc_T1w"))
        lab = ants.apply_transforms(fixed=t1, moving=ants.image_read(atlas_path),
                                    transformlist=[p("from-MNI152NLin6ASym_to-T1w_mode-image_xfm")],
                                    interpolator="genericLabel").numpy().astype(int)
        gm_img = nib.load(p("label-GM_probseg"))
        vox = float(np.prod(gm_img.header.get_zooms()[:3]))
        gm = np.asarray(gm_img.dataobj, dtype=np.float64)
        wm = np.asarray(nib.load(p("label-WM_probseg")).dataobj, dtype=np.float64)
        csf = np.asarray(nib.load(p("label-CSF_probseg")).dataobj, dtype=np.float64)
        assert gm.shape == lab.shape, (gm.shape, lab.shape)
        v = np.bincount(lab.ravel(), weights=gm.ravel(), minlength=N_LAB + 1)[1:] * vox
        nl = np.bincount(lab.ravel(), minlength=N_LAB + 1)[1:]
        cort = (lab > 0) & (lab <= 200)
        row = {"participant_id": sub, "TIV": (gm + wm + csf).sum() * vox, "GM_total": gm.sum() * vox,
               "cortex_gm_frac": float(gm[cort].mean()), "n_empty_labels": int((nl == 0).sum())}
        row.update({f"gm_{k + 1}": v[k] for k in range(N_LAB)})
        pd.Series(row).to_json(done)                     # per-subject cache: a restart resumes
        return row, "ok"
    except Exception as e:
        return {"participant_id": sub}, f"error {type(e).__name__}: {str(e)[:150]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cpac_dir"); ap.add_argument("atlas"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    anats = sorted(glob.glob(os.path.join(a.cpac_dir, "sub-*", "ses-1", "anat")))[:a.limit]
    print(len(anats), "subjects", flush=True)
    cache = a.out + ".d"
    os.makedirs(cache, exist_ok=True)
    rows, errs = [], 0
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for i, (row, st) in enumerate(pool.imap_unordered(one, [(x, a.atlas, cache) for x in anats]), 1):
            if st == "ok":
                rows.append(row)
            else:
                errs += 1
                print(row["participant_id"], st, flush=True)
            if i % 100 == 0:
                print(f"{i}/{len(anats)}", flush=True)
    df = pd.DataFrame(rows).sort_values("participant_id")
    df.to_csv(a.out, index=False)
    print(f"FINISHED {len(df)} ok {errs} errors | cortex GM fraction median "
          f"{df.cortex_gm_frac.median():.2f} (min {df.cortex_gm_frac.min():.2f}) | "
          f"subjects with an empty label {(df.n_empty_labels > 0).sum()}", flush=True)


if __name__ == "__main__":
    main()
