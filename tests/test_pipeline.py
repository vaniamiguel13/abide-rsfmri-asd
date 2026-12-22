"""Tests on synthetic data only: no ABIDE files are needed or allowed in the repository."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abidefc import evaluation  # noqa: E402
from abidefc.features import FunctionalConnectivity, LEiDA, leading_eigenvectors, make_features  # noqa: E402
from abidefc.ingestion import Dataset  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402

N_ROIS, N_T = 20, 120


def synthetic(n_subjects=40, sessions_per_subject=2, effect=0.0, seed=0):
    """Two groups; with effect > 0 the 'ASD' group shares a stronger common signal in ROIs 0-4."""
    rng = np.random.default_rng(seed)
    rows, series = [], []
    for s in range(n_subjects):
        dx = "ASD" if s % 2 else "TDC"
        for v in range(sessions_per_subject):
            ts = rng.standard_normal((N_ROIS, N_T))
            if dx == "ASD":
                ts[:5] += effect * rng.standard_normal(N_T)
            series.append(ts)
            rows.append(dict(session=f"S{s}_v{v}", subject_id=f"S{s}", DX=dx,
                             age_at_scan=8 + s % 10, sex="Male" if s % 3 else "Female",
                             scanner_manufacturer=["GE", "SIEMENS", "PHILIPS"][s % 3],
                             mean_fd_power=0.1 + 0.01 * (s % 5)))
    return Dataset(pd.DataFrame(rows), series, "synthetic", "bp")


def test_task_selection_and_label_order():
    ds = synthetic()
    idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
    assert len(idx) == len(ds.manifest)
    assert set(y) == {0, 1}
    assert (ds.manifest["DX"].iloc[idx][y == 1] == "ASD").all()  # ASD is the positive class


def test_fc_shape_and_symmetry():
    ts = np.random.default_rng(1).standard_normal((N_ROIS, N_T))
    x = FunctionalConnectivity().transform([ts], None)
    assert x.shape == (1, N_ROIS * (N_ROIS - 1) // 2)
    assert np.isfinite(x).all()


def test_leading_eigenvector_matches_full_eigendecomposition():
    ts = np.random.default_rng(2).standard_normal((N_ROIS, N_T))
    fast = leading_eigenvectors(ts)
    from scipy.signal import hilbert
    theta = np.angle(hilbert(ts - ts.mean(1, keepdims=True), axis=1))[:, 1:-1]
    for t in (0, 50, fast.shape[0] - 1):
        m = np.cos(theta[:, t][:, None] - theta[:, t][None, :])
        v = np.linalg.eigh(m)[1][:, -1]
        assert abs(abs(v @ fast[t]) - 1) < 1e-8
    assert fast.shape == (N_T - 2, N_ROIS)


def test_leida_occupancy_sums_to_one():
    ds = synthetic(n_subjects=6)
    feats = LEiDA(n_states=3).fit(ds.timeseries, ds.manifest)
    x = feats.transform(ds.timeseries, ds.manifest)
    assert np.allclose(x[:, :3].sum(axis=1), 1)
    assert (x[:, 3:] >= 0).all()


def test_cv_never_puts_a_subject_in_train_and_test():
    from sklearn.model_selection import StratifiedGroupKFold
    ds = synthetic()
    idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
    groups = ds.manifest["subject_id"].to_numpy()
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(idx, y, groups):
        assert not set(groups[train]) & set(groups[test])


def test_null_data_gives_chance_and_signal_is_detected():
    task = TASKS["asd_vs_tdc"]
    null = synthetic(effect=0.0, seed=3)
    idx, y = select(null.manifest, task)
    s_null, _ = evaluation.run(null, idx, y, task, "fc", "logreg", n_splits=4, n_repeats=2, log=lambda *_: None)
    assert s_null["pooled"]["auc"] < 0.75

    sig = synthetic(effect=1.5, seed=4)
    idx, y = select(sig.manifest, task)
    s_sig, preds = evaluation.run(sig, idx, y, task, "fc", "logreg", n_splits=4, n_repeats=2, log=lambda *_: None)
    assert s_sig["pooled"]["auc"] > 0.9
    assert {"p_TDC", "p_ASD"} <= set(preds.columns)


def test_permutation_keeps_subject_labels_consistent():
    ds = synthetic()
    idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
    groups = ds.manifest["subject_id"].to_numpy()
    yp = evaluation.permute_by_subject(y, groups, np.random.default_rng(0))
    for g in np.unique(groups):
        assert len(set(yp[groups == g])) == 1
    assert sorted(yp) == sorted(y)


def test_unknown_feature_block_is_rejected():
    with pytest.raises(ValueError):
        make_features("fc+nonsense")


def test_multik_leida_has_one_occupancy_per_state_and_sums_to_one_per_k():
    from abidefc.features import LEiDAMultiK
    ds = synthetic(n_subjects=6, sessions_per_subject=1)
    f = make_features("leida2-6", seed=0)
    assert isinstance(f, LEiDAMultiK)
    X = f.fit(ds.timeseries, ds.manifest).transform(ds.timeseries, ds.manifest)
    assert X.shape == (len(ds.timeseries), 2 + 3 + 4 + 5 + 6)
    assert len(f.feature_names()) == X.shape[1]
    start = 0
    for k in range(2, 7):
        assert np.allclose(X[:, start:start + k].sum(1), 1)
        start += k
    assert make_features("leida2-20").name == "leida2-20"
    assert len(make_features("leida2-20").ks) == 19 and sum(make_features("leida2-20").ks) == 209
    Xd = make_features("leida2-4d").fit(ds.timeseries, ds.manifest).transform(ds.timeseries, ds.manifest)
    assert Xd.shape[1] == 2 * (2 + 3 + 4)


def test_parallel_folds_match_serial():
    ds = synthetic(n_subjects=30, sessions_per_subject=2, effect=0.5)
    idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
    meta = ds.manifest.iloc[idx].reset_index(drop=True)
    series = [ds.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()
    a = evaluation.oof_scores_many(series, meta, y, groups, "fc", "logreg", 3, [0, 1], n_jobs=1)
    b = evaluation.oof_scores_many(series, meta, y, groups, "fc", "logreg", 3, [0, 1], n_jobs=2, threads_per_job=1)
    for p, q in zip(a, b):
        assert np.allclose(p, q)


def test_combat_removes_site_offsets_and_keeps_covariate_effect():
    from abidefc.features import ComBat
    rng = np.random.default_rng(0)
    n, p = 300, 20
    site = np.repeat(["A", "B", "C"], n // 3)
    age = rng.uniform(20, 80, n)
    noise = rng.normal(size=(n, p)) * np.select([site == "A"], [2.0], 1.0)[:, None]   # site A noisier
    X = noise + 0.05 * age[:, None] + np.select([site == "A", site == "B"], [3.0, -2.0], 0.0)[:, None]
    meta = pd.DataFrame({"scanner_manufacturer": site, "age_at_scan": age, "sex": "Male"})

    class Raw:
        name = "raw"
        def fit(self, s, m): return self
        def transform(self, s, m): return X[m.index.to_numpy()]

    tr, te = np.arange(0, n, 2), np.arange(1, n, 2)
    cb = ComBat(Raw()).fit(None, meta.iloc[tr])
    Xh = cb.transform(None, meta.iloc[te])
    means = [Xh[site[te] == s].mean() for s in "ABC"]
    assert np.ptp(means) < 0.5                       # site offsets (5 units apart) removed
    resid = Xh - 0.05 * age[te][:, None]
    sds = [resid[site[te] == s].std() for s in "ABC"]
    assert max(sds) / min(sds) < 1.3                 # site scale removed
    slope = np.polyfit(age[te], Xh.mean(1), 1)[0]
    assert abs(slope - 0.05) < 0.02                  # age effect preserved
    # unseen site is harmonised from its own data
    meta_new = meta.iloc[te].copy(); meta_new["scanner_manufacturer"] = "D"
    Xd = cb.transform(None, meta_new)
    assert np.isfinite(Xd).all()


def test_tangent_and_combat_specs_build_and_run():
    ds = synthetic(n_subjects=12, sessions_per_subject=1)
    meta = ds.manifest.copy()
    meta["scanner_manufacturer"] = np.where(np.arange(len(meta)) % 2, "A", "B")
    for spec, n in [("tangent", None), ("combat:tangent+confounds", None), ("combat:fc", None)]:
        f = make_features(spec).fit(ds.timeseries, meta)
        X = f.transform(ds.timeseries, meta)
        assert X.shape[0] == len(ds.timeseries) and np.isfinite(X).all()


def test_fc_handles_constant_roi():
    ts = np.random.default_rng(0).normal(size=(5, 50)); ts[2] = 0
    X = FunctionalConnectivity().transform([ts], None)
    assert np.isfinite(X).all()


def test_combat_handles_a_site_with_one_subject():
    from abidefc.features import ComBat
    rng = np.random.default_rng(1)
    site = np.array(["A"] * 40 + ["B"] * 40 + ["C"])
    X = rng.normal(size=(81, 10)) + (site == "A")[:, None]
    meta = pd.DataFrame({"scanner_manufacturer": site, "age_at_scan": rng.uniform(10, 40, 81), "sex": "Male"})

    class Raw:
        name = "raw"
        def fit(self, s, m): return self
        def transform(self, s, m): return X[m.index.to_numpy()]

    cb = ComBat(Raw()).fit(None, meta)
    assert np.isfinite(cb.transform(None, meta)).all()



def test_ventricle_mask_uses_training_subjects_only():
    from abidefc.features import VentricleROI, FunctionalConnectivity
    rng = np.random.default_rng(0)
    n_roi, n_vox, T = 4, 6, 60
    x = np.array([-10, -10, -10, 10, 10, 10.0])
    def subj(csf):
        ts = rng.normal(size=(n_roi + n_vox, T))
        return ts, dict(n_roi=n_roi, vent_valid=np.ones(n_vox, bool), vent_csf=np.array(csf), vent_x=x)
    train = [subj([1, 1, 0, 1, 1, 0]) for _ in range(5)]
    test = [subj([0, 0, 1, 0, 0, 1]) for _ in range(3)]          # opposite pattern, must not matter
    meta_tr = pd.DataFrame([m for _, m in train]); meta_te = pd.DataFrame([m for _, m in test])
    f = VentricleROI(FunctionalConnectivity()).fit([t for t, _ in train], meta_tr)
    assert f.left_.tolist() == [True, True, False, False, False, False]
    assert f.right_.tolist() == [False, False, False, True, True, False]
    X = f.transform([t for t, _ in test], meta_te)
    assert X.shape == (3, (n_roi + 2) * (n_roi + 1) // 2) and np.isfinite(X).all()
    ts0 = test[0][0]
    aug = f._augment([ts0], meta_te.iloc[:1])[0]
    assert np.allclose(aug[n_roi], ts0[n_roi:][[0, 1]].mean(0))   # left ROI = mean of training-mask voxels



def test_csfx_roi_is_looked_up_by_training_split(tmp_path):
    import hashlib
    from abidefc.features import CSFExtraROI, FunctionalConnectivity
    rng = np.random.default_rng(0)
    sess = [f"s{i}" for i in range(6)]
    series = [rng.normal(size=(3, 40)) for _ in sess]
    key = lambda ss: hashlib.sha1("\n".join(sorted(ss)).encode()).hexdigest()
    rois = {key(sess[:4]): {s: np.full(40, i, float) for i, s in enumerate(sess)}}
    f = tmp_path / "t.npy"; np.save(f, {"rois": rois}, allow_pickle=True)
    meta = pd.DataFrame({"session": sess, "csfroi_file": str(f)})
    c = CSFExtraROI(FunctionalConnectivity()).fit(series[:4], meta.iloc[:4])
    aug = c._augment(series[4:], meta.iloc[4:])
    assert aug[0].shape == (4, 40) and np.allclose(aug[0][3], 4) and np.allclose(aug[1][3], 5)
    with pytest.raises(KeyError):
        CSFExtraROI(FunctionalConnectivity()).fit(series[1:5], meta.iloc[1:5])   # split never pre-computed


def test_motion_residual_removes_fd_on_test_fold():
    from abidefc.features import make_features
    rng = np.random.default_rng(0)
    n, k = 2000, 6
    fd = rng.gamma(2, 0.08, n)
    series = [None] * n
    meta = pd.DataFrame(dict(mean_fd_power=fd, age_at_scan=10.0, sex="Male", scanner_manufacturer="A"))
    tr_, te = np.arange(1400), np.arange(1400, n)
    # a block whose features are mostly motion
    class Fake:
        name = "fake"
        def fit(self, s, m): return self
        def transform(self, s, m): return np.column_stack([m["mean_fd_power"] * 5 + rng.normal(0, .01, len(m)),
                                                         rng.normal(0, 1, len(m))])
    from abidefc.features import MotionResidual
    f = MotionResidual(Fake()).fit([series[i] for i in tr_], meta.iloc[tr_])
    X = f.transform([series[i] for i in te], meta.iloc[te])
    assert abs(np.corrcoef(X[:, 0], fd[te])[0, 1]) < 0.1 and X[:, 0].std() < 0.05
    assert make_features("fdres:tangent+confounds").name.startswith("fdres:")



def test_abide2_participants_mapping(tmp_path):
    from abidefc.ingestion_abide import read_participants
    f = tmp_path / "p.tsv"
    f.write_text("participant_id\tsite_id\tdx_group\tage_at_scan\tsex\n"
                 "29006\tABIDEII-BNI_1\t1\t48.0\t1\n29100\tABIDEII-NYU_1\t2\t9.5\t2\n"
                 "51244\tABIDEII-UCLA_Long\t1\t14\t1\n")
    pt = read_participants(f)
    assert list(pt["participant_id"]) == ["sub-29006", "sub-29100"]          # longitudinal site dropped
    assert list(pt["group"]) == ["ASD", "control"] and list(pt["sex"]) == ["M", "F"]
    assert list(pt["site"]) == ["II-BNI_1", "II-NYU_1"]


def test_external_test_never_shares_subjects():
    import pytest
    from abidefc.evaluation import external_test
    from abidefc.ingestion import Dataset
    from abidefc.labels import TASKS
    rng = np.random.default_rng(1)
    n = 80
    meta = pd.DataFrame(dict(subject_id=[f"s{i // 2}" for i in range(n)], session=[f"x{i}" for i in range(n)],
                             DX=["ASD", "TDC"] * (n // 2), age_at_scan=10.0, mean_fd_power=0.1, sex="Male",
                             scanner_manufacturer=["A"] * 40 + ["B"] * 40))
    ds = Dataset(meta, [rng.standard_normal((6, 50)) for _ in range(n)], "t", "bp")
    idx = np.arange(n); y = (meta["DX"] == "ASD").to_numpy(int)
    train = np.arange(n) < 41                       # splits subject s20 across train and test
    with pytest.raises(ValueError):
        external_test(ds, idx, y, TASKS["asd_vs_tdc"], "fc+confounds", "logreg", train)
    s, pred = external_test(ds, idx, y, TASKS["asd_vs_tdc"], "fc+confounds", "logreg", np.arange(n) < 40)
    assert s["n_test_sessions"] == 40 and set(pred["scanner_manufacturer"]) == {"B"}


def test_fold_accepts_memmapped_series(tmp_path):
    from abidefc.evaluation import _fold
    rng = np.random.default_rng(2)
    n = 40
    arrs = []
    for i in range(n):
        a = np.lib.format.open_memmap(tmp_path / f"{i}.npy", mode="w+", shape=(6, 60))
        a[:] = rng.standard_normal((6, 60)); arrs.append(np.load(tmp_path / f"{i}.npy", mmap_mode="r"))
    meta = pd.DataFrame(dict(age_at_scan=10.0, mean_fd_power=0.1, sex="Male", scanner_manufacturer="A"), index=range(n))
    y = np.arange(n) % 2
    test, p = _fold(arrs, meta, y, np.arange(n), np.arange(30), np.arange(30, n), "tangent+confounds", "logreg", 0, 2.0)
    assert p.shape == (10, 2)


def test_lagged_fc_asym_direction():
    """Region 1 copies region 0 one step later, so L_10 > L_01 and the (0, 1) entry, which is
    (L_01 - L_10) / 2, is negative; a third independent region gives about zero."""
    import numpy as np
    from abidefc.features import make_features
    rng = np.random.default_rng(0)
    a = rng.standard_normal(2001)
    ts = np.stack([a[1:], a[:-1], rng.standard_normal(2000)])
    X = make_features("lag1a").transform([ts], None)
    assert X.shape == (1, 3)
    assert X[0, 0] < -0.4 and abs(X[0, 1]) < 0.1 and abs(X[0, 2]) < 0.1


def test_phase_coherency_quadrature():
    """Two sinusoids 90 deg apart: Pearson r ~ 0 but PLV ~ 1 and |sin| ~ 1 (region 0 leads);
    an independent noise region has low PLV."""
    import numpy as np
    from abidefc.features import make_features
    t = np.arange(400) * 2.0
    rng = np.random.default_rng(1)
    w = 2 * np.pi * 0.05
    ts = np.stack([np.sin(w * t), np.sin(w * t - np.pi / 2), rng.standard_normal(400)])
    assert abs(np.corrcoef(ts[0], ts[1])[0, 1]) < 0.05
    plv = make_features("plv").transform([ts], None)[0]
    ph = make_features("phasei").transform([ts], None)[0]
    assert plv[0] > 0.95 and plv[1] < 0.5
    assert ph[0] > 0.95


def test_relative_alff_and_band_tangent_shapes():
    import numpy as np
    import pandas as pd
    from abidefc.features import make_features
    rng = np.random.default_rng(2)
    series = [rng.standard_normal((6, 150)) * np.arange(1, 7)[:, None] for _ in range(8)]
    meta = pd.DataFrame({"json_TR": [2.0] * 8})
    a = make_features("alff").transform(series, meta)
    assert a.shape == (8, 6) and np.allclose(a.mean(1), 0) and (np.diff(a[0]) > 0).all()
    f = make_features("tangent_s4").fit(series, meta)
    assert f.transform(series, meta).shape == (8, 15)


def test_leading_eigenvector_roi_antiphase():
    """Five regions in phase and one in anti-phase: the anti-phase region has V1 > 0 most of
    the time, the others almost never."""
    import numpy as np
    from abidefc.features import make_features
    rng = np.random.default_rng(3)
    t = np.arange(300) * 2.0
    base = np.sin(2 * np.pi * 0.04 * t)
    ts = np.stack([base + 0.2 * rng.standard_normal(300) for _ in range(5)] + [-base + 0.2 * rng.standard_normal(300)])
    X = make_features("lev").transform([ts], None)[0]
    assert X.shape == (12,)
    assert X[5] > 0.8 and X[:5].max() < 0.2


def test_antiphase_fraction():
    """In-phase pair ~0, anti-phase pair ~1, a pair whose phase difference drifts ~0.5."""
    import numpy as np
    from abidefc.features import make_features
    t = np.arange(400) * 2.0
    w = 2 * np.pi * 0.05
    ts = np.stack([np.sin(w * t), np.sin(w * t + 0.1), -np.sin(w * t), np.sin(1.25 * w * t)])
    X = make_features("antiph").transform([ts], None)[0]     # pairs (0,1),(0,2),(0,3),...
    assert X[0] < 0.05 and X[1] > 0.95 and 0.4 < X[2] < 0.6


def test_mlp_model_learns_separable_data():
    import numpy as np
    from abidefc.evaluation import make_model
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 30))
    y = (X[:, 0] + 0.3 * rng.standard_normal(400) > 0).astype(int)
    m = make_model("mlp", 0).fit(X[:300], y[:300], groups=np.arange(300))
    p = m.predict_proba(X[300:])[:, 1]
    assert p.shape == (100,) and ((p > 0.5) == y[300:]).mean() > 0.8


def test_gmvol_reads_table_and_fills_missing(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from abidefc import features
    tab = pd.DataFrame({"participant_id": ["sub-1", "sub-2"], "TIV": [1000.0, 2000.0],
                        "gm_1": [99.0, 399.0], "gm_2": [9.0, 19.0]})
    tab.to_csv(tmp_path / "gm.csv", index=False)
    monkeypatch.setenv("ABIDEFC_GM_CSV", str(tmp_path / "gm.csv"))
    monkeypatch.setattr(features.GreyMatterVolume, "_table", None)
    b = features.make_features("gmvol")
    meta_tr = pd.DataFrame({"participant_id": ["sub-1", "sub-2"]})
    b.fit(None, meta_tr)
    X = b.transform(None, pd.DataFrame({"participant_id": ["sub-2", "sub-9"]}))
    assert X.shape == (2, 3)
    assert np.isclose(X[0, 0], np.log(400 / 2000)) and np.isclose(X[0, 2], np.log(2000))
    assert np.allclose(X[1], b.transform(None, meta_tr).mean(0))      # missing -> training mean
    monkeypatch.setattr(features.GreyMatterVolume, "_table", None)


def test_normative_deviation_removes_control_age_trend():
    """Controls follow x = age; an ASD subject at x = age + 3 deviates, a control does not."""
    import numpy as np
    import pandas as pd
    from abidefc.features import NormativeDeviation

    class Raw:
        name = "raw"
        def fit(self, s, m): return self
        def transform(self, s, m): return np.asarray(s, float)

    rng = np.random.default_rng(0)
    age = rng.uniform(6, 40, 200)
    meta = pd.DataFrame({"age_at_scan": age, "sex": "Male", "scanner_manufacturer": "A",
                         "DX": ["TDC"] * 200})
    X = np.column_stack([age + rng.standard_normal(200), rng.standard_normal(200)])
    b = NormativeDeviation(Raw()).fit(X, meta)
    test = pd.DataFrame({"age_at_scan": [10.0, 30.0], "sex": "Male", "scanner_manufacturer": "A",
                         "DX": ["ASD", "TDC"]})
    z = b.transform(np.array([[13.0, 0.0], [30.0, 0.0]]), test)
    assert z[0, 0] > 2 and abs(z[1, 0]) < 1


def test_concatenate_runs_joins_same_subject():
    import numpy as np
    import pandas as pd
    from abidefc.ingestion_abide import concatenate_runs
    m = pd.DataFrame({"participant_id": ["sub-1", "sub-1", "sub-2"], "TR": [2.0, 2.0, 2.0],
                      "run": ["_run-1", "_run-2", ""], "session": ["a", "b", "c"], "n_vols": [100, 50, 80],
                      "mean_fd_power": [0.1, 0.4, 0.2], "mean_fd_jenkinson": [0.1, 0.4, 0.2]})
    s = [np.ones((3, 100)), 2 * np.ones((3, 50)), np.zeros((3, 80))]
    m2, s2 = concatenate_runs(m, s)
    assert list(m2["session"]) == ["sub-1_concat", "c"] and s2[0].shape == (3, 150)
    assert m2.loc[0, "n_vols"] == 150 and np.isclose(m2.loc[0, "mean_fd_power"], 0.2)


def test_brainjepa_embedding_block_reads_by_session(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from abidefc.features import BrainJEPAEmbedding
    p = tmp_path / "e.npz"
    np.savez(p, session=np.array(["a", "b"]), emb=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    monkeypatch.setenv("ABIDEFC_BJ_EMB", str(p))
    BrainJEPAEmbedding._table = None
    b = BrainJEPAEmbedding().fit(None, pd.DataFrame({"session": ["a", "b"]}))
    X = b.transform(None, pd.DataFrame({"session": ["b", "zz"]}))
    BrainJEPAEmbedding._table = None
    assert np.allclose(X, [[3.0, 4.0], [2.0, 3.0]])


def test_brainjepa_region_pca_fits_on_training_rows(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from abidefc.features import BrainJEPARegionPCA
    rng = np.random.default_rng(0)
    sess = np.array([f"s{i}" for i in range(30)])
    np.savez(tmp_path / "e.npz", session=sess)
    np.save(tmp_path / "r.npy", rng.standard_normal((30, 4, 6)).astype(np.float16))
    monkeypatch.setenv("ABIDEFC_BJ_ROI", f"{tmp_path / 'e.npz'}:{tmp_path / 'r.npy'}")
    BrainJEPARegionPCA._arrays = None
    b = BrainJEPARegionPCA(5).fit(None, pd.DataFrame({"session": sess[:20]}))
    Z = b.transform(None, pd.DataFrame({"session": list(sess[20:]) + ["missing"]}))
    BrainJEPARegionPCA._arrays = None
    assert Z.shape == (11, 5) and np.all(Z[-1] == 0) and np.abs(Z[:10]).sum() > 0


def test_voxel_leida_occupancy_reads_by_session(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from abidefc.features import VoxelLEiDAOccupancy
    p = tmp_path / "fo.csv"
    pd.DataFrame({"session": ["a", "b"], "n_tr": [100, 90], "fo_K2c1": [0.7, 0.5], "fo_K2c2": [0.3, 0.5]}).to_csv(p, index=False)
    monkeypatch.setenv("ABIDEFC_LEIDA_VOX", str(p))
    VoxelLEiDAOccupancy._table = None
    b = VoxelLEiDAOccupancy().fit(None, pd.DataFrame({"session": ["a", "b"]}))
    X = b.transform(None, pd.DataFrame({"session": ["b", "zz"]}))
    VoxelLEiDAOccupancy._table = None
    assert np.allclose(X, [[0.5, 0.5], [0.6, 0.4]])


def test_csf_inflow_coupling_block_fills_missing(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from abidefc.features import CSFInflowCoupling
    p = tmp_path / "c.csv"
    pd.DataFrame({"session": ["a", "b", "c"], "csf_ok": [1, 1, 0], "r_neg": [-0.2, -0.4, np.nan],
                  "lag_neg": [3, 1.5, np.nan], "r_pos": [0.1, 0.2, np.nan], "r_deriv": [0.3, 0.1, np.nan],
                  "csf_amp": [2.0, 4.0, np.nan], "gbold_amp": [0.5, 0.7, 0.6]}).to_csv(p, index=False)
    monkeypatch.setenv("ABIDEFC_CSF_CPL", str(p))
    CSFInflowCoupling._table = None
    b = CSFInflowCoupling().fit(None, pd.DataFrame({"session": ["a", "b", "c"]}))
    X = b.transform(None, pd.DataFrame({"session": ["c", "zz"]}))
    CSFInflowCoupling._table = None
    assert X.shape == (2, 7) and X[0, 0] == 0 and X[1, 0] == 0 and np.isclose(X[0, 1], -0.3)


def test_svm_model_separates_nonlinear_classes():
    import numpy as np
    from abidefc.evaluation import make_model
    rng = np.random.default_rng(0)
    X = rng.standard_normal((240, 5)); y = (np.linalg.norm(X[:, :2], axis=1) > 1.2).astype(int)
    m = make_model("svm", 0).fit(X[:160], y[:160], groups=np.arange(160))
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[160:], m.predict_proba(X[160:])[:, 1]) > 0.85


def test_tangent_node_strength_shape():
    import numpy as np
    from abidefc.features import make_features
    rng = np.random.default_rng(0)
    series = [rng.standard_normal((6, 80)) for _ in range(10)]
    f = make_features("tangentnode").fit(series, None)
    assert f.transform(series, None).shape == (10, 12)


def test_lowrank_recovers_planted_region_signal():
    import numpy as np
    from nilearn.connectome import sym_matrix_to_vec
    from sklearn.metrics import roc_auc_score
    from abidefc.evaluation import LowRankLogistic
    rng = np.random.default_rng(0); R, n = 12, 400
    u = np.zeros(R); u[:3] = 1
    M = rng.standard_normal((n, R, R)); M = (M + M.transpose(0, 2, 1)) / 2
    y = rng.integers(0, 2, n); M += 0.8 * (2 * y - 1)[:, None, None] * np.outer(u, u)[None]
    X = np.hstack([sym_matrix_to_vec(M, discard_diagonal=True), rng.standard_normal((n, 2))])
    m = LowRankLogistic(n_rois=R, rank=1, alpha=0.01).fit(X[:300], y[:300])
    assert roc_auc_score(y[300:], m.decision_function(X[300:])) > 0.85
    assert set(np.argsort(-m.region_importance_)[:3]) == {0, 1, 2}


def test_lowrank_works_inside_grid_search():
    import numpy as np
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from abidefc.evaluation import LowRankLogistic
    rng = np.random.default_rng(0); X = rng.standard_normal((60, 66 + 2)); y = rng.integers(0, 2, 60)
    g = GridSearchCV(LowRankLogistic(n_rois=12, rank=1, max_iter=20), {"alpha": [0.1, 1.0]},
                     cv=StratifiedGroupKFold(3), scoring="balanced_accuracy")
    g.fit(X, y, groups=np.arange(60))
    assert g.predict_proba(X).shape == (60, 2)


def test_prototypes_capture_two_subtypes_a_linear_model_misses():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from abidefc.evaluation import PrototypeMixture
    rng = np.random.default_rng(0); R = 12; L = R * (R - 1) // 2; n = 600
    y = rng.integers(0, 2, n); sub = rng.integers(0, 2, n)
    X = rng.standard_normal((n, L + 2))
    X[:, :10] += np.where(y[:, None] == 1, np.where(sub[:, None] == 1, 2.0, -2.0), 0.0)   # ASD: two opposite subtypes
    tr, te = slice(0, 400), slice(400, None)
    lin = roc_auc_score(y[te], LogisticRegression().fit(X[tr], y[tr]).decision_function(X[te]))
    pro = roc_auc_score(y[te], PrototypeMixture(n_rois=R, n_pca=10, k=2, C=1.0).fit(X[tr], y[tr]).decision_function(X[te]))
    assert lin < 0.65 and pro > 0.85


def test_lowrank_gpu_matches_cpu():
    import numpy as np, pytest
    from abidefc.evaluation import LowRankLogistic
    if not LowRankLogistic._gpu():
        pytest.skip("no PyTorch GPU in this environment")
    rng = np.random.default_rng(1); X = rng.standard_normal((200, 66 + 2)); y = rng.integers(0, 2, 200)
    c = LowRankLogistic(n_rois=12, rank=1, alpha=1.0, device="cpu").fit(X, y)
    g = LowRankLogistic(n_rois=12, rank=1, alpha=1.0, device="cuda").fit(X, y)
    assert np.corrcoef(c.decision_function(X), g.decision_function(X))[0, 1] > 0.99


def test_sign_constrained_logistic_follows_training_direction():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from abidefc.evaluation import make_model, SignConstrainedLogistic
    rng = np.random.default_rng(0); R = 12; L = R * (R - 1) // 2; n = 300
    y = rng.integers(0, 2, n); X = rng.standard_normal((n, L + 3))
    X[:, :5] += 0.8 * y[:, None]; X[:, 5:10] -= 0.8 * y[:, None]          # 5 edges up, 5 down in ASD
    m = SignConstrainedLogistic(n_rois=R, C=1.0).fit(X[:200], y[:200])
    assert (m.coef_[:L] >= -1e-10).all() and set(np.flatnonzero(m.sign_[:10] < 0)) == set(range(5, 10))
    assert roc_auc_score(y[200:], m.decision_function(X[200:])) > 0.85
    g = make_model("signlr", 0); g.estimator.set_params(n_rois=R); g.fit(X, y, groups=np.arange(n))
    assert g.predict_proba(X).shape == (n, 2)


def test_enet_is_sparse():
    import numpy as np
    from abidefc.evaluation import make_model
    rng = np.random.default_rng(0); X = rng.standard_normal((200, 300)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = make_model("enet", 0).fit(X, y, groups=np.arange(200)).best_estimator_
    coef = m.named_steps["logisticregression"].coef_[0]
    assert (coef == 0).mean() > 0.5 and abs(coef[0]) > 0


def test_gpu_enet_matches_sklearn_saga():
    import numpy as np, pytest
    pytest.importorskip("torch")
    from sklearn.linear_model import LogisticRegression
    from abidefc.evaluation import ElasticNetLogisticGPU
    rng = np.random.default_rng(0); X = rng.standard_normal((300, 40)); y = (X[:, 0] - X[:, 1] + rng.standard_normal(300) > 0.5).astype(int)
    for l1 in (0.01, 0.5):
        ref = LogisticRegression(solver="saga", l1_ratio=l1, C=0.05, class_weight="balanced", max_iter=20000, tol=1e-8).fit(X, y)
        m = ElasticNetLogisticGPU(C=0.05, l1_ratio=l1, tol=1e-9, max_iter=20000).fit(X, y)
        assert np.abs(m.coef_ - ref.coef_[0]).max() < 1e-3 and abs(m.intercept_ - ref.intercept_[0]) < 1e-3


def test_site_tuned_models_fit():
    import numpy as np, pytest
    pytest.importorskip("torch")
    from abidefc.evaluation import make_model
    rng = np.random.default_rng(0); n = 240; L = 232 * 231 // 2
    y = rng.integers(0, 2, n); X = rng.standard_normal((n, L + 3)); X[:, :20] += 0.7 * y[:, None]
    sites = np.repeat(np.arange(8), n // 8)
    g = make_model("pcaenet", 0); g.set_params(param_grid={"pca__pca__n_components": [20], "clf__l1_ratio": [0.5], "clf__C": [0.1]})
    assert g.fit(X, y, groups=sites).predict_proba(X).shape == (n, 2)
    e = make_model("enetgrid", 0); e.set_params(param_grid={"elasticnetlogisticgpu__l1_ratio": [0.1], "elasticnetlogisticgpu__C": [0.01]})
    assert e.fit(X, y, groups=sites).score(X, y) > 0.6


def test_site_projection_removes_site_offsets_but_keeps_diagnosis():
    from abidefc.features import SiteProjection
    rng = np.random.default_rng(0)
    n, p = 600, 40
    site = np.repeat(["A", "B", "C"], n // 3)
    prev = np.select([site == "A", site == "B"], [0.2, 0.5], 0.8)                 # different ASD mix
    asd = rng.random(n) < prev
    w = np.zeros(p); w[:5] = 1.0                                                  # diagnosis direction
    off = {"A": np.r_[np.zeros(5), 3 * rng.normal(size=p - 5)], "B": np.zeros(p),
           "C": np.r_[np.zeros(5), 3 * rng.normal(size=p - 5)]}                    # site offsets, orthogonal to w
    X = rng.normal(size=(n, p)) + np.outer(asd, w) + np.array([off[s] for s in site])
    meta = pd.DataFrame({"scanner_manufacturer": site, "DX": np.where(asd, "ASD", "TDC")})

    class Raw:
        name = "raw"
        def fit(self, s, m): return self
        def transform(self, s, m): return X[m.index.to_numpy()]

    sp = SiteProjection(Raw()).fit(None, meta)
    Xp = sp.transform(None, meta)
    tdc = ~asd
    site_means = np.array([Xp[tdc & (site == s)].mean(0) for s in "ABC"])
    assert np.abs(site_means - site_means.mean(0)).max() < 0.5                    # offsets of 3 SD removed
    gap = (Xp[asd].mean(0) - Xp[tdc].mean(0))[:5]
    assert gap.min() > 0.8                                                        # diagnosis signal kept
    assert sp.V_.shape[0] == 2                                                    # 3 sites -> 2 directions


def test_site_weights_equalise_sites_and_reach_the_model():
    site = np.array(["a"] * 30 + ["b"] * 10)
    w = evaluation.site_weights(site)
    assert np.isclose(w.mean(), 1) and np.isclose(w[site == "a"].sum(), w[site == "b"].sum())
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 5)), np.tile([0, 1], 20)
    X[site == "b", 0] += 3 * y[site == "b"]  # signal only in the small site
    fit = lambda w: evaluation.make_model("logregsw", 0).set_params(param_grid={"logisticregression__C": [1.0]}).fit(
        X, y, groups=np.arange(40), logisticregression__sample_weight=w).best_estimator_[-1].coef_[0, 0]
    assert fit(w) > fit(np.ones(40))  # upweighting site b strengthens its feature


def test_fold_feature_cache_reuses_features(tmp_path, monkeypatch):
    from abidefc.evaluation import _fold
    rng = np.random.default_rng(3)
    n = 40
    arrs = [rng.standard_normal((6, 60)) for _ in range(n)]
    meta = pd.DataFrame(dict(age_at_scan=10.0, mean_fd_power=0.1, sex="Male", scanner_manufacturer="A"), index=range(n))
    y = np.arange(n) % 2
    args = (meta, y, np.arange(n), np.arange(30), np.arange(30, n), "tangent+confounds", "logreg", 0, 2.0)
    monkeypatch.setenv("ABIDEFC_FEATURE_CACHE", str(tmp_path / "c"))
    _, p1 = _fold(arrs, *args)
    assert len(list((tmp_path / "c").glob("*.npz"))) == 1
    _, p2 = _fold([a * 0 for a in arrs], *args)  # series ignored on a cache hit
    assert np.allclose(p1, p2)


def test_rtangent_shrinkage_interpolates_between_global_and_site_mean():
    import pandas as pd
    from abidefc.features import SiteRecenteredTangent, make_features
    rng = np.random.default_rng(0)
    series = [rng.standard_normal((6, 80)) * (1 + 2 * (i >= 8)) for i in range(16)]
    meta = pd.DataFrame({"scanner_manufacturer": ["A"] * 8 + ["B"] * 8})
    plain = SiteRecenteredTangent().fit(series, meta)
    tiny = SiteRecenteredTangent(lam=1e-9).fit(series, meta)
    huge = SiteRecenteredTangent(lam=1e9).fit(series, meta)
    for s in "AB":
        assert np.allclose(tiny.means_[s], plain.means_[s], atol=1e-6)
        assert np.allclose(huge.means_[s], huge.gsq_ @ huge.gsq_, atol=1e-6)
    assert make_features("rtangent20").lam == 20 and make_features("rtangent").lam is None


def test_pcorroas_matches_inverse_covariance():
    from sklearn.covariance import OAS
    from abidefc.features import make_features
    rng = np.random.default_rng(1)
    ts = rng.standard_normal((5, 200))
    v = make_features("pcorroas").fit([ts], None).transform([ts], None)[0]
    P = np.linalg.inv(OAS().fit(ts.T).covariance_)
    pc = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
    assert v.shape == (10,) and np.isclose(np.tanh(v[0]), pc, atol=1e-6)


def test_logreglw_downweights_flipped_labels():
    from abidefc.evaluation import make_model
    rng = np.random.default_rng(0)
    n, p = 240, 20
    X = rng.standard_normal((n, p))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0).astype(int)
    flip = rng.choice(n, 24, replace=False)
    y[flip] = 1 - y[flip]
    sites = np.repeat(np.arange(8), n // 8)
    m = make_model("logreglw", 0).fit(X, y, groups=np.arange(n), sites=sites)
    clean = np.setdiff1d(np.arange(n), flip)
    assert m.weights_[flip].mean() < m.weights_[clean].mean() - 0.3
    assert m.predict_proba(X).shape == (n, 2) and m.weights_.min() >= 0.2


def test_confoundsnofd_drops_motion_only():
    import pandas as pd
    from abidefc.features import make_features
    meta = pd.DataFrame({"age_at_scan": [10.0, 12.0], "mean_fd_power": [0.1, 0.5], "sex": ["Male", "Female"],
                         "scanner_manufacturer": ["A", "B"]})
    full = make_features("confounds").fit(None, meta).transform(None, meta)
    nofd = make_features("confoundsnofd").fit(None, meta).transform(None, meta)
    assert full.shape[1] == nofd.shape[1] + 1 and np.allclose(np.delete(full, 1, axis=1), nofd)


def test_confoundsnosite_drops_site_only():
    import pandas as pd
    from abidefc.features import make_features
    meta = pd.DataFrame({"age_at_scan": [10.0, 12.0], "mean_fd_power": [0.1, 0.5], "sex": ["Male", "Female"],
                         "scanner_manufacturer": ["A", "B"]})
    full = make_features("confounds").fit(None, meta).transform(None, meta)
    nosite = make_features("confoundsnosite").fit(None, meta).transform(None, meta)
    assert nosite.shape == (2, 3) and np.allclose(full[:, :3], nosite)
