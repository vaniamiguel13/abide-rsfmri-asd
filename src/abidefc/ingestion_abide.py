"""Load the ABIDE C-PAC cohort (scripts/abide_extract_ts.py) as a Dataset.

Inputs, all outside this repository:
  <abide_dir>/per_scan/<sub>[_run-NN].npz
  participants.tsv: participant_id, site, group (ASD / control), age, sex, fiq, ...

Site is stored in `scanner_manufacturer` so the confound block, leave-scanner-out and any
site harmonisation use it unchanged. TR differs between sites (about 1.5 to 3 s), so only
TR-invariant features (FC, LEiDA fractional occupancy) are comparable across sites.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .ingestion import Dataset

QC_MAX_FD_JENKINSON = 0.55
# ABIDE II longitudinal follow-ups of ABIDE I participants: never use them as independent data.
ABIDE2_EXCLUDED_SITES = ("ABIDEII-UCLA_Long", "ABIDEII-UPSM_Long")
MOTION_SENSITIVITY_FD_POWER = 0.5


def read_participants(tsv) -> pd.DataFrame:
    """ABIDE I participants.tsv as is; the ABIDE II one (participant_id without 'sub-', site_id,
    dx_group 1 = ASD / 2 = control, age_at_scan, sex 1 = M / 2 = F) mapped to the same columns.
    ABIDE II sites get an 'II-' prefix so they never share a site label with ABIDE I."""
    pt = pd.read_csv(tsv, sep="\t", na_values=["n/a"], dtype={"participant_id": str})
    if "group" in pt.columns:
        return pt
    pt = pt[~pt["site_id"].isin(ABIDE2_EXCLUDED_SITES)]
    return pd.DataFrame({
        "participant_id": "sub-" + pt["participant_id"].str.strip(),
        "site": pt["site_id"].str.replace("ABIDEII-", "II-", regex=False),
        "group": pt["dx_group"].map({1: "ASD", 2: "control"}),
        "age": pt["age_at_scan"],
        "sex": pt["sex"].map({1: "M", 2: "F"}),
    })


def build_abide_manifest(abide_dir, participants_tsv, max_empty_rois=0, qc_atlas=None) -> tuple[pd.DataFrame, dict]:
    """QC uses the empty-ROI count of every atlas stored in the file, so all atlases share the
    same sample and their predictions can be compared or ensembled scan by scan. qc_atlas: count
    empty ROIs of that stored atlas only (atlases not used in the analysis then drop no one)."""
    abide_dir = Path(abide_dir)
    files = sorted((abide_dir / "per_scan").glob("sub-*.npz"))
    rows = []
    for f in files:
        z = np.load(f)
        empty = [int(z[k]) for k in z.files if k.startswith("n_empty_rois__")] or [int(z["n_empty_rois"])]
        if qc_atlas and f"n_empty_rois__{qc_atlas}" in z.files:
            empty = [int(z[f"n_empty_rois__{qc_atlas}"])]
        rows.append(dict(npz=str(f), participant_id=str(z["sub"]), run=str(z["run"]), TR=float(z["TR"]),
                         n_vols=int(z["n_vols"]), n_empty_rois=max(empty),
                         mean_fd_power=float(z["mean_fd_power"]),
                         mean_fd_jenkinson=float(z["mean_fd_jenkinson"])))
    m = pd.DataFrame(rows)
    pt = read_participants(participants_tsv)
    m = m.merge(pt, on="participant_id", how="left")
    m["DX"] = m["group"].replace({"control": "TDC"})
    m["subject_id"] = m["participant_id"]
    m["session"] = m["participant_id"] + m["run"]
    m["scanner_manufacturer"] = m["site"]
    m["age_at_scan"] = m["age"]
    m["sex"] = m["sex"].replace({"M": "Male", "F": "Female"})
    m["json_TR"] = m["TR"]
    m["motion_sensitivity_exclude"] = m["mean_fd_power"] > MOTION_SENSITIVITY_FD_POWER

    counts = {"extracted": len(m)}
    for name, keep in [("label", m["DX"].isin(["ASD", "TDC"])),
                       ("empty_rois_ok", m["n_empty_rois"] <= max_empty_rois),
                       ("fd_jenkinson_ok", m["mean_fd_jenkinson"] <= QC_MAX_FD_JENKINSON),
                       ("min_100_vols", m["n_vols"] >= 100)]:
        m = m[keep.loc[m.index]]
        counts[name] = len(m)
    counts["subjects"] = int(m["subject_id"].nunique())
    return m.reset_index(drop=True), counts


def regress_global(ts, gs):
    """Global signal regression: remove the projection of each ROI series on the global signal."""
    g = np.column_stack([gs - gs.mean(), np.ones_like(gs)])
    beta, *_ = np.linalg.lstsq(g, ts.T, rcond=None)
    return (ts.T - g @ beta).T


# Atlases derived from the stored combined ones by selecting ROI rows. In the combined files the
# Schaefer cortical parcels are labels 1..N and the 32 Tian subcortical parcels follow, with no
# voxel overlap, so the cortical-only series are exactly those of the Schaefer atlas alone.
DERIVED_ATLASES = {
    "schaefer200": ("schaefer200tian32", slice(0, 200)),
    "schaefer400": ("schaefer400tian32", slice(0, 400)),
    "tian32": ("schaefer200tian32", slice(200, 232)),
    "schaefer200_csfx20": ("schaefer200tian32_csfx20", slice(0, 200)),
    "tian32_csfx20": ("schaefer200tian32_csfx20", slice(200, 232)),
    # same series as schaefer200tian32, read from the cerebellum extraction (same sessions)
    "schaefer200tian32_fromcb": ("schaefer200tian32cb", slice(0, 232)),
    "cereb27": ("schaefer200tian32cb", slice(232, 259)),
}


def concatenate_runs(manifest, series):
    """One row per participant: the runs of a subject acquired with the same TR are demeaned per
    ROI and joined in time, so the connectivity is estimated from the total scan time. n_vols is
    summed and mean FD is the volume-weighted mean. Subjects with one run are unchanged."""
    m = manifest.reset_index(drop=True)
    rows, out = [], []
    for (pid, _tr), g in m.groupby(["participant_id", "TR"], sort=False):
        ix = g.index.to_list()
        if len(ix) == 1:
            rows.append(m.loc[ix[0]]); out.append(series[ix[0]]); continue
        r = m.loc[ix[0]].copy()
        w = g["n_vols"].to_numpy(float)
        r["run"], r["session"], r["n_vols"] = "_concat", pid + "_concat", int(w.sum())
        for c in ("mean_fd_power", "mean_fd_jenkinson"):
            r[c] = float(np.average(g[c], weights=w))
        rows.append(r)
        out.append(np.hstack([series[i] - series[i].mean(axis=1, keepdims=True) for i in ix]))
    return pd.DataFrame(rows).reset_index(drop=True), out


def load_abide(abide_dir, participants_tsv, variant="bp", max_empty_rois=0, atlas=None, gsr=False,
               csf=False, ventricles=False, csf_fold_rois=None, qc_atlas_only=False, concat_runs=False) -> Dataset:
    """csf=True loads the series with the ventricular CSF signal also regressed (ts_bp_csf__*)."""
    stored, rows = DERIVED_ATLASES.get(atlas, (atlas, slice(None)))
    manifest, counts = build_abide_manifest(abide_dir, participants_tsv, max_empty_rois,
                                            qc_atlas=stored if qc_atlas_only else None)
    base = ("ts_bp_csf" if csf else "ts_bp") if variant == "bp" else "ts_nobp"
    key = f"{base}__{stored}" if stored else base
    series, vent_rows = [], []
    for p in manifest["npz"]:
        z = np.load(p)
        ts = z[key][rows].astype(np.float64)
        if gsr:
            ts = regress_global(ts, z[("gs_bp_csf" if csf else "gs_bp") if variant == "bp" else "gs_nobp"].astype(np.float64))
        if ventricles:
            if "vent_ts_bp" not in z.files:
                raise ValueError(f"{p}: no ventricle voxels; extract with --ventricle-voxels")
            vent_rows.append((ts.shape[0], z["vent_valid"], z["vent_csf"], z["vent_x_mm"]))
            ts = np.vstack([ts, np.nan_to_num(z["vent_ts_bp"].astype(np.float64))])
        series.append(ts)
    if ventricles:
        manifest = manifest.copy()
        manifest["n_roi"] = [r[0] for r in vent_rows]
        manifest["vent_valid"] = [r[1] for r in vent_rows]
        manifest["vent_csf"] = [r[2] for r in vent_rows]
        manifest["vent_x"] = [r[3] for r in vent_rows]
    if concat_runs:
        if ventricles:
            raise ValueError("concat_runs and ventricles cannot be combined")
        manifest, series = concatenate_runs(manifest, series)
        counts["after_concat_runs"] = len(manifest)
    if csf_fold_rois:
        manifest = manifest.copy()
        manifest["csfroi_file"] = str(csf_fold_rois)
    ds = Dataset(manifest, series, f"abide_cpac_wm{'_csf' if csf else ''}_{atlas or 'schaefer100'}{'_gsr' if gsr else ''}", variant)
    ds.qc_counts = counts
    return ds


def load_abide_cohorts(dirs, participants, names, **kw) -> Dataset:
    """Concatenate several ABIDE extractions (e.g. ABIDE I and II) into one Dataset with a
    `cohort` column. Subjects of a later cohort that also appear in an earlier one (same
    participant_id) are dropped from the later one, so no person is in two cohorts."""
    if not (len(dirs) == len(participants) == len(names)):
        raise ValueError("--abide-dir, --abide-participants and --cohorts need the same length")
    manifests, series, counts, seen = [], [], {}, set()
    for d, t, name in zip(dirs, participants, names):
        ds = load_abide(d, t, **kw)
        m = ds.manifest.copy()
        m["cohort"] = name
        keep = ~m["participant_id"].isin(seen).to_numpy()
        c = dict(ds.qc_counts)
        c["dropped_in_earlier_cohort"] = int((~keep).sum())
        counts[name] = c
        seen |= set(m["participant_id"])
        manifests.append(m[keep])
        series += [ts for ts, k in zip(ds.timeseries, keep) if k]
        package = ds.package_name
    out = Dataset(pd.concat(manifests, ignore_index=True), series, f"{package}_{'+'.join(names)}", kw.get("variant", "bp"))
    out.qc_counts = counts
    return out
