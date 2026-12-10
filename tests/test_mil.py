import numpy as np
import pandas as pd

from abidefc.features import WindowTangentBags

try:                     # torch lives in another environment (brainjepa); run there with run_mil_selfcheck.py
    import torch  # noqa: F401
except ImportError:
    import pytest
    pytest.skip("torch not installed", allow_module_level=True)
from abidefc.evaluation import MILClassifier  # noqa: E402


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
