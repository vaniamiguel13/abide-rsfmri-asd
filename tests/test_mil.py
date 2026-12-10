import numpy as np
import pandas as pd

from abidefc.features import WindowTangentBags

try:                     # torch lives in another environment (brainjepa); run there with run_mil_selfcheck.py
    import torch  # noqa: F401
except ImportError:
    import pytest
    pytest.skip("torch not installed", allow_module_level=True)
from abidefc.evaluation import BNTClassifier, LogRegVREx, MILClassifier  # noqa: E402


def _bags(n=300, W=8, K=6, seed=0):
    """Label 1 iff one random window of the bag carries a signal on feature 0; bags have 4..8 windows."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, W * K + W), np.float32)
    y = rng.integers(0, 2, n)
    for i in range(n):
        nw = rng.integers(4, W + 1)
        B = rng.standard_normal((nw, K))
        if y[i]:
            B[rng.integers(nw), 0] += 4.0
        X[i, :nw * K] = B.ravel()
        X[i, W * K:W * K + nw] = 1
    return X, y


def test_attention_finds_the_informative_window_and_ignores_padding():
    from sklearn.metrics import roc_auc_score
    X, y = _bags()
    Xt, yt = _bags(seed=1)
    att = MILClassifier("attn", max_win=8, n_ens=2, max_epochs=400, patience=60).fit(X, y)
    mean = MILClassifier("mean", max_win=8, n_ens=2, max_epochs=400, patience=60).fit(X, y)
    a, m = roc_auc_score(yt, att.predict_proba(Xt)[:, 1]), roc_auc_score(yt, mean.predict_proba(Xt)[:, 1])
    assert a > 0.9 and a > m
    X2 = Xt.copy()
    pad = np.repeat(Xt[:, -8:] < 0.5, 6, axis=1)              # padded window slots
    X2[:, :48][pad] = 99.0
    np.testing.assert_allclose(att.predict_proba(X2), att.predict_proba(Xt), atol=1e-6)


def test_window_bags_shape_and_mask():
    rng = np.random.default_rng(0)
    series = [rng.standard_normal((10, n)) for n in (120, 200, 300)]
    meta = pd.DataFrame({"json_TR": [2.0, 2.0, 1.0]})
    f = WindowTangentBags(win_s=40, step_s=20, n_comp=5, max_win=12).fit(series, meta)
    X = f.transform(series, meta)
    assert X.shape == (3, 12 * 5 + 12)
    n_win = X[:, -12:].sum(1)
    assert n_win.tolist() == [11, 12, 12]       # 120 vols @2s: (120-20)/10+1 = 11; longer ones capped at 12
    assert np.all(X[0, 11 * 5:12 * 5] == 0)     # padding is zero


def test_bnt_rebuilds_the_matrix_and_learns_an_edge_signal_with_vrex():
    from nilearn.connectome import sym_matrix_to_vec
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    R, n = 8, 160
    M = rng.normal(size=(n, R, R)); M = (M + M.transpose(0, 2, 1)) / 2
    y = np.tile([0, 1], n // 2)
    M[y == 1, 3, 1] += 1.5; M[y == 1, 1, 3] += 1.5
    X = np.concatenate([sym_matrix_to_vec(M, discard_diagonal=True), rng.normal(size=(n, 2))], 1)
    m = BNTClassifier(n_rois=R, d=16, heads=2, n_ens=1, max_steps=200, warmup=20, beta=10.0, min_site=5,
                      device="cpu").fit(X[:120], y[:120], sites=np.repeat([0, 1, 2], 40))
    A, E = m._split(X)
    z = (X - m.mu_) / m.sd_
    assert np.allclose(A[:, 3, 1], A[:, 1, 3]) and np.allclose(A[:, 1, 0], z[:, 0]) and E.shape == (n, 2)
    assert roc_auc_score(y[120:], m.decision_function(X[120:])) > 0.8


def test_bnt2_site_batches_and_attention_readout():
    from nilearn.connectome import sym_matrix_to_vec
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    R, n = 8, 240
    M = rng.normal(size=(n, R, R)); M = (M + M.transpose(0, 2, 1)) / 2
    y = np.tile([0, 1], n // 2)
    M[y == 1, 3, 1] += 1.5; M[y == 1, 1, 3] += 1.5
    X = sym_matrix_to_vec(M, discard_diagonal=True)
    site = np.repeat([0, 1, 2, 3], n // 4)
    m = BNTClassifier(n_rois=R, d=16, heads=2, n_ens=1, readout="attn", batch_sites=3, batch_per_site=8,
                      edge_drop=0.1, lr=1e-3, max_steps=400, warmup=20, patience=100, beta=10.0, device="cpu")
    b = m._batch(np.arange(n), y, site, np.random.default_rng(0))
    assert len(b) == 24 and len(np.unique(site[b])) == 3 and y[b].sum() == 12
    m.fit(X[:180], y[:180], sites=site[:180])
    assert roc_auc_score(y[180:], m.decision_function(X[180:])) > 0.8


def test_logregvrex_drops_site_columns_and_equalises_site_risks():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(2)
    R, n = 6, 240
    L = R * (R - 1) // 2
    y = np.tile([0, 1], n // 2)
    site = np.repeat([0, 1, 2], n // 3)
    E = rng.normal(size=(n, L)); E[:, 0] += 1.0 * y  # shared signal
    E[site == 0, 1] += 2.0 * y[site == 0]            # signal only at site 0 (easy site)
    onehot = (site[:, None] == np.arange(3)).astype(float)
    X = np.hstack([E, rng.normal(size=(n, 3)), onehot])
    m0 = LogRegVREx(beta=0.0, n_rois=R, device="cpu").fit(X, y, groups=np.arange(n), sites=site)
    m1 = LogRegVREx(beta=100.0, n_rois=R, device="cpu").fit(X, y, groups=np.arange(n), sites=site)
    assert m1.coef_.shape == (L + 3,)  # site one-hot columns dropped
    assert m1.site_risk_.var() < m0.site_risk_.var()
    assert roc_auc_score(y, m1.decision_function(X)) > 0.75
