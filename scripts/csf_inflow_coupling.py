"""Global BOLD - CSF inflow coupling per scan (Fultz et al. 2019; Han et al. 2021).

CSF inflow: fresh (unsaturated) CSF entering the imaging volume from below brightens the most
inferior slices. For every scan the 4th-ventricle/cisternal CSF mask (MNI, group CSF frequency
>= 0.5 in a box around the 4th ventricle) is warped to the scan's BOLD space with C-PAC's own
MNI->bold transform (genericLabel). If the mask reaches one of the 2 most inferior slices, the CSF
signal is the mean RAW (unprocessed BIDS) signal of the mask voxels in the lowest such slice
(no motion correction, which would mix the inflow slice with its neighbours), as % change.
gBOLD: mean over cortical voxels (Schaefer-400 mask warped to bold space) of C-PAC's
motion-corrected, non-denoised bold-space series. Both: first 5 volumes dropped, linear detrend,
band-pass 0.01-0.1 Hz. Features: cross-correlation gBOLD(t) vs CSF(t+lag) - most negative r for
CSF lagging 0..+8 s and its lag, most positive r for lags -8..0 s, correlation of -d gBOLD/dt
with CSF (max over 0..+4 s), CSF and gBOLD amplitudes. No diagnosis is used.

    python csf_inflow_coupling.py <cpac_dir> <bids_dir> <out.csv> [--workers N]
"""
import argparse
import glob
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

ATL = "/data/datasets/vmiguel/atlases/"
V4 = ATL + "fourth_ventricle_MNI_2mm.nii.gz"
CTX = ATL + "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
DROP, EDGE = 5, 2


def prep(x, tr):
    from scipy.signal import butter, detrend, sosfiltfilt
    x = detrend(np.asarray(x, float)[DROP:])
    nyq = 0.5 / tr
    sos = butter(2, [0.01 / nyq, min(0.1 / nyq, 0.95)], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def xcorr(a, b, tr, lo, hi):
    """r(lag) = corr(a(t), b(t + lag)) for lags lo..hi seconds (TR steps)."""
    out = []
    for k in range(int(np.ceil(lo / tr)), int(np.floor(hi / tr)) + 1):
        if k >= 0:
            x, y = a[:len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[:len(b) + k]
        out.append((k * tr, np.corrcoef(x, y)[0, 1]))
    return out


def one(args):
    func, bids_dir = args
    import ants
    import nibabel as nib
    base = os.path.basename(func)
    sub = base.split("_")[0]
    # session as in the ingestion manifest: participant + the entities between task-rest and desc
    # (e.g. "_run-1_acq-pedj" in ABIDE II), so the table joins the analysed sessions
    suffix = re.search(r"task-rest(.*)_desc-preproc_bold", base).group(1)
    ents = dict(t.split("-", 1) for t in suffix.split("_") if "-" in t)
    row = {"session": sub + suffix}
    try:
        d = os.path.dirname(func)
        pre = func.replace("_desc-preproc_bold.nii.gz", "")
        ref = ants.image_read(pre + "_desc-mean_bold.nii.gz")
        xfm = [pre + "_from-MNI152NLin6ASym_to-bold_mode-image_xfm.nii.gz"]
        v4 = ants.apply_transforms(ref, ants.image_read(V4), xfm, interpolator="genericLabel").numpy() > 0
        ctx = ants.apply_transforms(ref, ants.image_read(CTX), xfm, interpolator="genericLabel").numpy() > 0
        def same(r):   # raw BIDS file with the same entities (order and zero-padding may differ)
            got = dict(t.split("-", 1) for t in os.path.basename(r).split("_") if "-" in t)
            return all(k in got and (got[k] == v or (v.isdigit() and got[k].isdigit() and int(got[k]) == int(v)))
                       for k, v in ents.items())
        raws = [r for r in glob.glob(os.path.join(bids_dir, sub, "**", f"{sub}*task-rest*_bold.nii*"), recursive=True)
                if same(r)]
        if len(raws) != 1:
            return {**row, "csf_ok": 0, "note": f"raw files {len(raws)}"}
        rimg = nib.load(raws[0])
        tr = float(rimg.header.get_zooms()[3]); tr = tr / 1000 if tr > 100 else tr
        pimg = nib.load(func)
        # C-PAC de-obliques by rewriting the header only: the voxel array must be the same, which is
        # checked on the content (raw mean image vs C-PAC mean bold), not on the header.
        if rimg.shape[:3] != v4.shape:
            return {**row, "csf_ok": 0, "note": f"shape mismatch {rimg.shape[:3]} vs {v4.shape}"}
        n_t = rimg.shape[3]
        rm = np.asarray(rimg.dataobj[..., DROP:min(n_t, DROP + 20)], dtype=np.float32).mean(-1)
        r_grid = float(np.corrcoef(rm.ravel(), ref.numpy().ravel())[0, 1])
        if r_grid < 0.95:
            return {**row, "csf_ok": 0, "note": f"raw and C-PAC arrays differ (r {r_grid:.2f})"}
        # inferior end of the slab: slice axis = the voxel axis most aligned with S (C-PAC header)
        A = pimg.affine
        ax = int(np.argmax(np.abs(A[2, :3])))
        order = range(rimg.shape[ax]) if A[2, ax] > 0 else range(rimg.shape[ax] - 1, -1, -1)
        edge = list(order)[:EDGE]
        pick = None
        for k in edge:
            sl = [slice(None)] * 3; sl[ax] = k
            n = int(v4[tuple(sl)].sum())
            if n >= 3:
                pick = (k, n, edge.index(k)); break
        g = np.asarray(pimg.dataobj, dtype=np.float32)[ctx].mean(0)
        gb = prep(g, tr)
        graw = np.asarray(rimg.dataobj, dtype=np.float32)[ctx].mean(0)[DROP:]    # raw, for the amplitude
        row.update(tr=tr, gbold_amp=float(np.std(prep(np.r_[np.zeros(DROP), graw], tr)) / graw.mean() * 100))
        if pick is None:
            return {**row, "csf_ok": 0, "note": "4th ventricle not in the inferior slices"}
        k, n, pos = pick
        sl = [slice(None)] * 4; sl[ax] = k
        vol = np.asarray(rimg.dataobj[tuple(sl)], dtype=np.float32)            # 2-D slice x T
        msk = v4[tuple(sl[:3])]
        c = vol[msk].mean(0)
        c = (c / c[DROP:].mean() - 1) * 100
        cs = prep(c, tr)
        gz, cz = (gb - gb.mean()) / gb.std(), (cs - cs.mean()) / cs.std()
        pos_lags = xcorr(gz, cz, tr, 0, 8)
        neg = min(pos_lags, key=lambda t: t[1])
        pre_lags = xcorr(gz, cz, tr, -8, 0)
        dg = -np.gradient(gz)
        der = max(xcorr(dg, cz, tr, 0, 4), key=lambda t: t[1])
        row.update(csf_ok=1, grid_r=r_grid, edge_slice=pos, n_vox=n, r_neg=neg[1], lag_neg=neg[0],
                   r_pos=max(pre_lags, key=lambda t: t[1])[1], r_deriv=der[1],
                   csf_amp=float(np.std(c[DROP:])), note="")
        return row
    except Exception as e:
        return {**row, "csf_ok": 0, "note": f"error {type(e).__name__}: {str(e)[:120]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cpac_dir"); ap.add_argument("bids_dir"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    funcs = sorted(glob.glob(os.path.join(a.cpac_dir, "sub-*", "ses-*", "func", "*_desc-preproc_bold.nii.gz")))
    funcs = [f for f in funcs if "space-" not in os.path.basename(f)][:a.limit]
    print(len(funcs), "scans", flush=True)
    with Pool(a.workers, maxtasksperchild=50) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one, [(f, a.bids_dir) for f in funcs]), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f"{i}/{len(funcs)}", flush=True)
    df = pd.DataFrame(rows).sort_values("session")
    df.to_csv(a.out, index=False)
    ok = df[df.csf_ok == 1]
    print(f"FINISHED {len(df)} scans | usable CSF inflow {len(ok)} | notes: {df.note.value_counts().head(5).to_dict()}")
    if len(ok):
        print(ok[["r_neg", "lag_neg", "r_pos", "r_deriv", "csf_amp"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
