"""Probabilistic-map extraction: one-hot maps must give the same series as the label atlas."""
import nibabel as nib
import numpy as np

from abidefc import roi_extract


def test_onehot_maps_match_label_atlas(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    lab = np.zeros((4, 4, 4), int)
    lab[:2], lab[2:] = 1, 2
    lab[0, 0, 0] = 0
    maps = np.stack([(lab == k).astype(np.float32) for k in (1, 2)], axis=-1)
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(lab.astype(np.int16), aff), tmp_path / "lab.nii.gz")
    nib.save(nib.Nifti1Image(maps, aff), tmp_path / "maps.nii.gz")
    bold = rng.normal(100, 1, (4, 4, 4, 40)).astype(np.float32)
    nib.save(nib.Nifti1Image(bold, aff), tmp_path / "bold.nii.gz")
    monkeypatch.setattr(roi_extract, "ATLAS_DIR", str(tmp_path))
    monkeypatch.setitem(roi_extract.ATLASES, "lab", "lab.nii.gz")
    monkeypatch.setitem(roi_extract.ATLASES, "maps", "maps.nii.gz")
    out = tmp_path / "o.npz"
    assert roi_extract.extract(str(tmp_path / "bold.nii.gz"), None, None, 2.0, out,
                               atlases=["lab", "maps"], sub="s", run="") == "ok"
    z = np.load(out)
    np.testing.assert_allclose(z["ts_nobp__maps"], z["ts_nobp__lab"], atol=1e-4)
    np.testing.assert_allclose(z["ts_bp__maps"], z["ts_bp__lab"], atol=1e-4)
    assert z["n_empty_rois__maps"] == 0
