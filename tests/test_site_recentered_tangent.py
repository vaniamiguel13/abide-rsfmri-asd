import numpy as np
import pandas as pd

from abidefc.features import SiteRecenteredTangent, TangentFC


def _data(seed=0):
    rng = np.random.default_rng(seed)
    mix = [np.eye(6), np.eye(6) + 0.6 * rng.standard_normal((6, 6))]   # site B: distorted connectivity
    series, site = [], []
    for s in range(2):
        for _ in range(10):
            series.append(mix[s] @ rng.standard_normal((6, 120)))
            site.append("AB"[s])
    return series, pd.DataFrame({"scanner_manufacturer": site})


def test_single_site_equals_nilearn_tangent():
    series, meta = _data()
    meta["scanner_manufacturer"] = "A"
    X = SiteRecenteredTangent().fit(series, meta).transform(series, meta)
    ref = TangentFC().fit(series, meta).transform(series, meta)
    np.testing.assert_allclose(X, ref, atol=1e-5)


def test_each_site_centred_and_unseen_site_uses_own_mean():
    series, meta = _data()
    f = SiteRecenteredTangent().fit(series, meta)
    X = f.transform(series, meta)
    for s in "AB":
        assert np.abs(X[meta.scanner_manufacturer == s].mean(0)).max() < 1e-3   # Karcher mean property
    trA = (meta.scanner_manufacturer == "A").to_numpy()
    g = SiteRecenteredTangent().fit([t for t, k in zip(series, trA) if k], meta[trA])
    Xb = g.transform([t for t, k in zip(series, trA) if not k], meta[~trA])     # B unseen in training
    np.testing.assert_allclose(Xb, X[~trA], atol=1e-5)
