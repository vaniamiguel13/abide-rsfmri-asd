#!/usr/bin/env python3
"""registration_qc.py - registration / coverage QC of ALL scans (run on Scorpion).
Compares the voxels with signal in each MNI BOLD with the template brain:
dice, coverage, outside (signal outside the brain), offset_mm (displacement).
Flags outliers (median -/+ 5 MAD, or offset > 10 mm) and makes contact sheets
of all scans, worst first.   python registration_qc.py --workers 16"""
import argparse, csv, glob, os, sys, time
from multiprocessing import Pool
import numpy as np, nibabel as nib, scipy.io as sio
from scipy.ndimage import binary_dilation, binary_erosion, binary_closing, binary_fill_holes
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CPAC    = "/home/vmiguel/Desktop/ABIDE/RESULTS/output/pipeline_cpac-adni-ants-mean-best-for-csf"
ATLAS   = "/home/vmiguel/Documents/MATLAB/LEiDA/utilities/ParcelsMNI2mm.mat"
ORDER   = os.path.expanduser("~/data_info_only.mat")
PATTERN = "*space-MNI152NLin6ASym_desc-preproc_bold.nii.gz"
THR = dict(offset_mm=10.0)
PER_PAGE = 60

_TPL = _TPLD = _AFF = _C0 = _CACHE = None
def _init(tpl, tpld, aff, c0, cache):
    global _TPL, _TPLD, _AFF, _C0, _CACHE
    _TPL, _TPLD, _AFF, _C0, _CACHE = tpl, tpld, aff, c0, cache


def one(path):
    cf = os.path.join(_CACHE, os.path.basename(path).replace(".nii.gz", ".npz")) if _CACHE else None
    if cf and os.path.exists(cf):
        z = np.load(cf)
        return (path, float(z["dice"]), float(z["cov"]), float(z["outside"]), float(z["off"]),
                z["sg"], z["ax"], "")
    r = _one(path)
    if cf and not r[7]:
        np.savez_compressed(cf, dice=r[1], cov=r[2], outside=r[3], off=r[4], sg=r[5], ax=r[6])
    return r


def _one(path):
    try:
        sig = np.asarray(nib.load(path).dataobj, dtype=np.float32).std(axis=3) > 0
        inter = np.sum(sig & _TPL)
        dice = 2 * inter / (sig.sum() + _TPL.sum())
        cov = inter / _TPL.sum()
        outside = np.sum(sig & ~_TPLD) / max(sig.sum(), 1)
        if sig.any():
            c = nib.affines.apply_affine(_AFF, np.argwhere(sig).mean(0))
            off = float(np.linalg.norm(c - _C0))
        else:
            off = np.nan
        x0, z0 = sig.shape[0] // 2, int(round(np.argwhere(_TPL)[:, 2].mean()))
        return path, dice, cov, outside, off, sig[x0, :, :].copy(), sig[:, :, z0].copy(), ""
    except Exception as e:
        return path, np.nan, np.nan, np.nan, np.nan, None, None, str(e)


def read_order(f):
    m = sio.loadmat(f, variable_names=["data_info"], squeeze_me=True, struct_as_record=False)
    return [str(d.name) for d in np.atleast_1d(m["data_info"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/vmiguel/Desktop/ABIDE/Registration_QC")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpac-dir", default=CPAC)
    ap.add_argument("--atlas", default=ATLAS)
    ap.add_argument("--order", default=ORDER, help="data_info_only.mat (scan order), or 'none'")
    ap.add_argument("--done-log", default=None, help="C-PAC processing_log.txt: only subjects with an 'OK <id>' line")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)
    t0 = time.time()

    files = sorted(glob.glob(os.path.join(a.cpac_dir, "**", PATTERN), recursive=True))
    if a.done_log:
        done = {f"sub-{ln.split()[1]}" for ln in open(a.done_log) if ln.startswith("OK ")}
        files = [f for f in files if os.path.basename(f).split("_")[0] in done]
    if a.order != "none":
        by = {os.path.basename(f): f for f in files}
        names = read_order(a.order)
        missing = [n for n in names if n not in by]
        if missing:
            sys.exit(f"{len(missing)} data_info scans not on disk, e.g. {missing[:3]}")
        files = [by[n] for n in names]
    print(f"Scans (data_info order): {len(files)}")

    tpl = np.rint(sio.loadmat(a.atlas)["V_Yeo7"]).astype(int) > 0      # grey matter labels
    tpl = binary_fill_holes(binary_closing(tpl, iterations=3))          # solid brain (adds white matter)
    ref = nib.load(files[0])
    if ref.shape[:3] != tpl.shape:
        sys.exit(f"Grid mismatch: BOLD {ref.shape[:3]} vs template {tpl.shape}")
    tpld = binary_dilation(tpl, iterations=2)
    aff = ref.affine
    c0 = nib.affines.apply_affine(aff, np.argwhere(tpl).mean(0))
    edge = tpl & ~binary_erosion(tpl)
    zmid = int(round(np.argwhere(tpl)[:, 2].mean()))

    res = []
    with Pool(a.workers, initializer=_init, initargs=(tpl, tpld, aff, c0, os.path.join(a.out, 'cache'))) as pool:
        for i, r in enumerate(pool.imap(one, files, chunksize=1), 1):
            res.append(r)
            if i == 1 or i % 100 == 0 or i == len(files):
                el = time.time() - t0
                print(f"  {i}/{len(files)}  ({el/60:.1f} min, ~{el/i*(len(files)-i)/60:.0f} min left)", flush=True)

    arr = lambda j: np.array([r[j] for r in res], float)
    D0, C0, X0, O0 = arr(1), arr(2), arr(3), arr(4)
    def mad_lim(v, side):
        m = np.nanmedian(v); s_ = 1.4826 * np.nanmedian(np.abs(v - m))
        return m - 5 * s_ if side == "low" else m + 5 * s_
    lim = dict(dice=mad_lim(D0, "low"), coverage=mad_lim(C0, "low"),
               outside=mad_lim(X0, "high"), offset_mm=max(THR["offset_mm"], mad_lim(O0, "high")))
    print("Flag limits (median -/+ 5 MAD): " + ", ".join(f"{k} {v:.3f}" for k, v in lim.items()))
    rows = []
    for k, (p, d, cv, o, off, sg, ax, err) in enumerate(res, 1):
        reasons = []
        if not np.isfinite(d) or d < lim["dice"]:            reasons.append("low dice")
        if np.isfinite(off) and off > lim["offset_mm"]:      reasons.append("displaced")
        if np.isfinite(o) and o > lim["outside"]:            reasons.append("signal outside brain")
        if np.isfinite(cv) and cv < lim["coverage"]:         reasons.append("low coverage")
        if err:                                              reasons.append("ERROR " + err)
        rows.append(dict(order=k, scan=os.path.basename(p).split("_space-")[0],
                         subject=os.path.basename(p).split("_")[0],
                         dice=round(d, 3), coverage=round(cv, 3), outside=round(o, 3),
                         offset_mm=round(off, 1), suspect=int(bool(reasons)), reasons="; ".join(reasons)))
    order = sorted(range(len(rows)), key=lambda i: (np.nan_to_num(rows[i]["dice"], nan=-1)))
    with open(os.path.join(a.out, "registration_qc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows([rows[i] for i in order])

    sus = np.array([r["suspect"] for r in rows], bool)
    print(f"\nDice      median {np.nanmedian(D0):.3f} [{np.nanmin(D0):.3f}-{np.nanmax(D0):.3f}]")
    print(f"Coverage  median {np.nanmedian(C0):.3f} [{np.nanmin(C0):.3f}-{np.nanmax(C0):.3f}]")
    print(f"Outside   median {np.nanmedian(X0):.3f} [{np.nanmin(X0):.3f}-{np.nanmax(X0):.3f}]")
    print(f"Offset mm median {np.nanmedian(O0):.1f} [{np.nanmin(O0):.1f}-{np.nanmax(O0):.1f}]")
    print(f"SUSPECT scans: {sus.sum()}  (low dice {np.sum(D0 < lim['dice'])}, displaced {np.sum(O0 > lim['offset_mm'])}, "
          f"signal outside {np.sum(X0 > lim['outside'])}, low coverage {np.sum(C0 < lim['coverage'])})")

    fig, axs = plt.subplots(1, 4, figsize=(14, 3))
    for axh, v, nm in zip(axs, [D0, C0, X0, O0], ["dice", "coverage", "outside", "offset_mm"]):
        axh.hist(v[np.isfinite(v)], 60, color="0.5"); axh.axvline(lim[nm], color="r")
        axh.set_yscale("log"); axh.set_title(nm, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "registration_qc_hist.png"), dpi=130); plt.close(fig)

    ncol = 10
    for pg, start in enumerate(range(0, len(order), PER_PAGE), 1):
        idx = order[start:start + PER_PAGE]
        nrow = int(np.ceil(len(idx) / (ncol // 2)))
        fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 1.25, nrow * 1.35))
        axs = np.atleast_2d(axs)
        for a_ in axs.ravel(): a_.axis("off")
        for j, i in enumerate(idx):
            p, d, cv, o, off, sg, axl, err = res[i]
            rr, cc = divmod(j, ncol // 2)
            for q, (im, ed) in enumerate([(sg, edge[edge.shape[0] // 2, :, :]), (axl, edge[:, :, zmid])]):
                a_ = axs[rr, 2 * cc + q]
                if im is None: continue
                rgb = np.zeros(im.shape + (3,)); rgb[im] = 0.75; rgb[ed] = [0.9, 0.1, 0.1]
                a_.imshow(np.rot90(rgb), interpolation="nearest")
            col = "red" if rows[i]["suspect"] else "black"
            axs[rr, 2 * cc].set_title(f"{rows[i]['subject']} d={d:.2f} {off:.0f}mm", fontsize=5, color=col, loc="left")
        fig.suptitle(f"Registration QC page {pg} (worst first). Grey = signal, red = template outline; "
                     f"red title = suspect", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"registration_qc_sheet_{pg:02d}.png"), dpi=120); plt.close(fig)
    print(f"\nSaved table, histograms and {pg} contact sheets in {a.out} ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
