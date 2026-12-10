"""ROI time-series extraction from C-PAC MNI outputs, for ABIDE
cohorts so both go through identical steps.

Steps per scan, for every atlas in one pass over the BOLD image:
  1. mean BOLD signal in each parcel, using only voxels with non-zero variance (inside the
     acquired field of view);
  2. ts_nobp: C-PAC output as is (24 motion + mean WM + detrending already regressed);
  3. ts_bp: 0.01-0.1 Hz Butterworth order 2 (filtfilt); the C-PAC confounds are filtered
     with the same filter and re-regressed (Hallquist et al., 2013).
The global signal (mean over all valid voxels) is processed the same way and saved, so
global signal regression can be applied at load time without re-extracting.

Output keys: ts_nobp / ts_bp (default atlas, for backward compatibility),
ts_nobp__<atlas> / ts_bp__<atlas>, nvox__<atlas>, n_empty_rois__<atlas>, gs_nobp, gs_bp, ...
"""

from __future__ import annotations

import functools
import os
import re

import numpy as np
from scipy import sparse
from scipy.signal import butter, filtfilt

ATLAS_DIR = os.environ.get("ABIDEFC_ATLAS_DIR", "/data/datasets/vmiguel/atlases")
ATLASES = {
    "schaefer100": "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    "schaefer200tian32": "Schaefer200_7Networks_Tian32_combined_2mm.nii.gz",
    "schaefer400tian32": "Schaefer400_7Networks_Tian32_combined_2mm.nii.gz",
    "basc122": "BASC122_FSLMNI152_2mm.nii.gz",
    # voxels that are CSF (C-PAC FAST mask in MNI) in >20% of ABIDE I subjects removed (label-free)
    "schaefer200tian32_csfx20": "Schaefer200_7Networks_Tian32_combined_2mm_csfx20.nii.gz",
    # labels 1..232 as schaefer200tian32, then 27 cerebellar lobules (FSL MNIfnirt maxprob thr25;
    # Vermis Crus I dropped, 1 voxel left at 2 mm) as 233..259
    "schaefer200tian32cb": "Schaefer200_7Networks_Tian32_Cereb28_combined_2mm.nii.gz",
    # Brain-JEPA input: Tian Scale III subcortex (1..50) then Schaefer-400 7-network order (51..450)
    "bj450": "BrainJEPA450_Tian50_Schaefer400_7N_2mm.nii.gz",
    # DiFuMo 256 (Dadi et al., 2020), probabilistic 4-D maps resampled (continuous) to this grid;
    # series are the least-squares fit of the maps to each volume, as nilearn's NiftiMapsMasker
    "difumo256": "DiFuMo256_FSLMNI152_2mm.nii.gz",
}
VENTRICLES = "HO_lateral_ventricles_thr25_2mm.nii.gz"
# extra-ventricular CSF candidates: group CSF frequency >= 0.30 in ABIDE I, outside the lateral ventricles
CSF_CANDIDATES = "ABIDE1_csf_candidates_extravent_f030.nii.gz"
DEFAULT_ATLAS = "schaefer100"
ATLAS = os.path.expanduser(
    "~/cpac_custom_atlases/Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")


def load_1d(path):
    rows = []
    for line in open(path):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rows.append([float(x) for x in re.split(r"[\s,\t]+", s)])
        except ValueError:
            pass
    w = min(len(r) for r in rows)
    return np.array([r[:w] for r in rows])


def bandpass(x, tr, lo=0.01, hi=0.1, order=2):
    nyq = 0.5 / tr
    b, a = butter(order, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
    x = x - x.mean(axis=0)
    return filtfilt(b, a, x, axis=0, padlen=min(3 * max(len(a), len(b)), x.shape[0] - 1))


@functools.lru_cache(maxsize=None)
def _load_atlas(path):
    """Label atlas (3-D, int) or probabilistic maps (4-D, float32); cached once per worker process."""
    import nibabel as nib
    a = np.asarray(nib.load(path).dataobj)
    return a.astype(np.float32) if a.ndim == 4 else a.astype(int)


def _load_atlases(names):
    if names is None:
        return {DEFAULT_ATLAS: _load_atlas(ATLAS)}
    return {n: _load_atlas(os.path.join(ATLAS_DIR, ATLASES[n])) for n in names}


def csf_signal(X, valid, csf_mask_path):
    """Mean BOLD in the subject's CSF mask (MNI) within the lateral ventricles, eroded by one voxel
    (falls back to the non-eroded mask, then to the ventricles alone). Returns (signal, n_voxels, source)."""
    import nibabel as nib
    from scipy.ndimage import binary_erosion
    vent = np.asarray(nib.load(os.path.join(ATLAS_DIR, VENTRICLES)).dataobj) > 0
    cands = []
    if csf_mask_path and os.path.exists(csf_mask_path):
        csf = np.asarray(nib.load(csf_mask_path).dataobj) > 0
        cands += [("csf_eroded&ventricles", binary_erosion(csf) & vent), ("csf&ventricles", csf & vent)]
    cands.append(("ventricles", vent))
    idx = -np.ones(valid.shape, dtype=np.int64)
    idx[valid] = np.arange(valid.sum())
    for src, m in cands:
        rows = idx[m & valid]
        rows = rows[rows >= 0]
        if len(rows) >= 5:
            return X[rows].mean(axis=0), len(rows), src
    return None, 0, "none"


def extract(bold_path, confounds_path, motion_path, tr, out_path, atlas_path=None, atlases=None,
            csf_mask_path=None, ventricle_voxels=False, csf_voxels_npy=None, **meta):
    """ventricle_voxels: also save, for every voxel of the Harvard-Oxford lateral-ventricle mask,
    its band-passed series (same nuisance handling as the ROIs, CSF NOT regressed), whether it has
    signal in this scan, whether the subject's own FAST mask calls it CSF, and its MNI x coordinate.
    A ventricle ROI can then be defined later from a group mask of TRAINING subjects only."""
    """Extract one scan and write a compressed .npz. Returns 'ok' or a short failure reason.
    atlases: list of names in ATLASES (multi-atlas); None keeps the single Schaefer-100 output."""
    import nibabel as nib
    img = nib.load(bold_path)
    maps = _load_atlases(atlases)
    for a in maps.values():
        if img.shape[:3] != a.shape[:3]:
            return f"grid mismatch {img.shape}"
    data = img.get_fdata(dtype=np.float32)            # scaled in float32: no float64 copy of the 4-D image
    n_vols = data.shape[3]
    valid = np.zeros(data.shape[:3], dtype=bool)       # slice by slice: std over the whole 4-D array
    for z in range(data.shape[2]):                     # makes several image-sized temporaries (long scans)
        valid[:, :, z] = data[:, :, z].std(axis=-1) > 0
    X = data[valid].astype(np.float64)                 # valid voxels x time
    del data

    confs = None
    if confounds_path and os.path.exists(confounds_path):
        c = load_1d(confounds_path)
        if c.shape[0] == n_vols:
            c = c[:, c.std(axis=0) > 0]
            confs = np.column_stack([bandpass(c, tr), np.ones(n_vols)])

    def to_bp(y, extra=None):                          # y: time x k; extra: additional raw regressors
        yf = bandpass(y, tr)
        R = confs
        if extra is not None:
            ef = bandpass(extra, tr)
            R = np.column_stack([ef, np.ones(n_vols)]) if R is None else np.column_stack([R, ef])
        if R is not None:
            beta, *_ = np.linalg.lstsq(R, yf, rcond=None)
            yf = yf - R @ beta
        return yf

    csf, csf_n, csf_src = csf_signal(X, valid, csf_mask_path) if csf_mask_path is not None else (None, 0, "not requested")

    out = {}
    for name, atlas in maps.items():
        if atlas.ndim == 4:                            # probabilistic maps: least-squares unmixing
            W = atlas[valid].astype(np.float64)        # valid voxels x maps
            nvox = (W > 0).sum(axis=0).astype(int)
            ts = np.linalg.lstsq(W.T @ W, W.T @ X, rcond=None)[0]
            ts[nvox == 0] = 0.0
        else:
            lab = atlas[valid]
            k = int(atlas.max())
            keep = lab > 0
            M = sparse.csr_matrix((np.ones(keep.sum()), (lab[keep] - 1, np.flatnonzero(keep))),
                                  shape=(k, X.shape[0]))
            nvox = np.asarray(M.sum(axis=1)).ravel().astype(int)
            ts = np.asarray(M @ X) / np.maximum(nvox, 1)[:, None]
            ts[nvox == 0] = 0.0
        out[f"ts_nobp__{name}"] = ts.astype(np.float32)
        out[f"ts_bp__{name}"] = to_bp(ts.T).T.astype(np.float32)
        if csf is not None:
            out[f"ts_bp_csf__{name}"] = to_bp(ts.T, csf[:, None]).T.astype(np.float32)
        out[f"nvox__{name}"] = nvox
        out[f"n_empty_rois__{name}"] = int((nvox == 0).sum())
    if ventricle_voxels:
        vimg = nib.load(os.path.join(ATLAS_DIR, VENTRICLES))
        vent = np.asarray(vimg.dataobj) > 0
        ijk = np.argwhere(vent)
        lin = -np.ones(valid.shape, dtype=np.int64)
        lin[valid] = np.arange(valid.sum())
        rows = lin[vent]                                  # -1 where the voxel has no signal
        vts = np.full((len(rows), n_vols), np.nan)
        ok = rows >= 0
        if ok.any():
            vts[ok] = to_bp(X[rows[ok]].T).T
        csfm = np.zeros(len(rows), dtype=bool)
        if csf_mask_path and os.path.exists(csf_mask_path):
            csfm = (np.asarray(nib.load(csf_mask_path).dataobj) > 0)[vent]
        out["vent_ts_bp"] = vts.astype(np.float32)
        out["vent_valid"] = ok
        out["vent_csf"] = csfm
        out["vent_x_mm"] = (vimg.affine @ np.c_[ijk, np.ones(len(ijk))].T)[0].astype(np.float32)
    if csf_voxels_npy:
        cmask = np.asarray(nib.load(os.path.join(ATLAS_DIR, CSF_CANDIDATES)).dataobj) > 0
        lin = -np.ones(valid.shape, dtype=np.int64)
        lin[valid] = np.arange(valid.sum())
        rows = lin[cmask]
        ok = rows >= 0
        vts = np.zeros((len(rows), n_vols), dtype=np.float16)
        if ok.any():
            vts[ok] = to_bp(X[rows[ok]].T).T.astype(np.float16)   # same handling as ROIs, CSF not regressed
        np.save(csf_voxels_npy, vts)
        csfm = np.zeros(len(rows), dtype=bool)
        if csf_mask_path and os.path.exists(csf_mask_path):
            csfm = (np.asarray(nib.load(csf_mask_path).dataobj) > 0)[cmask]
        out["csfx_valid"], out["csfx_csf"] = ok, csfm
    gs = X.mean(axis=0)
    out["gs_nobp"] = gs.astype(np.float32)
    out["gs_bp"] = to_bp(gs[:, None])[:, 0].astype(np.float32)
    if csf is not None:
        out["gs_bp_csf"] = to_bp(gs[:, None], csf[:, None])[:, 0].astype(np.float32)
        out["csf_nobp"] = csf.astype(np.float32)
    out["csf_n_voxels"], out["csf_source"] = csf_n, csf_src
    first = DEFAULT_ATLAS if DEFAULT_ATLAS in maps else next(iter(maps))
    out["ts_nobp"], out["ts_bp"] = out[f"ts_nobp__{first}"], out[f"ts_bp__{first}"]
    out["roi_nvox_valid"], out["n_empty_rois"] = out[f"nvox__{first}"], out[f"n_empty_rois__{first}"]

    fdp = fdj = np.array([np.nan])
    if motion_path and os.path.exists(motion_path):
        mot = np.genfromtxt(motion_path, delimiter="\t", names=True)
        fdp, fdj = mot["Framewise_displacement_power"], mot["Framewise_displacement_Jenkinson"]
    np.savez_compressed(
        out_path, TR=tr, n_vols=n_vols, n_regressors_bp=0 if confs is None else confs.shape[1] - 1,
        atlases=np.array(list(maps)), mean_fd_power=float(np.mean(fdp)),
        mean_fd_jenkinson=float(np.mean(fdj)), pct_fd_power_gt05=float(np.mean(fdp > 0.5) * 100),
        **out, **meta)
    return "ok"
