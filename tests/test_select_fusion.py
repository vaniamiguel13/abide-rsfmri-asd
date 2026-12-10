import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("select_fusion", Path(__file__).resolve().parents[1] / "scripts/select_fusion.py")
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


def test_scale_modes_within_units():
    rng = np.random.default_rng(0)
    P = rng.uniform(0.05, 0.95, (200, 3))
    units = np.repeat([0, 1], 100)
    assert np.array_equal(sf.scale(P, "prob"), P)
    R = sf.scale(P, "rank", units)
    assert np.allclose(R[units == 0].max(0), 1) and np.allclose(R[units == 1].min(0), 1 / 100)
    Z = sf.scale(P, "zlogit", units)
    for u in (0, 1):
        assert np.allclose(Z[units == u].mean(0), 0) and np.allclose(Z[units == u].std(0), 1)
    # ordering inside a unit is kept by both transforms
    for T in (R, Z):
        assert (np.argsort(T[units == 0, 0]) == np.argsort(P[units == 0, 0])).all()


def test_rank_fusion_is_not_dominated_by_an_overconfident_member():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 500)
    good = 1 / (1 + np.exp(-(1.2 * (y - 0.5) + rng.normal(0, 1, y.size))))           # informative, moderate
    loud = 1 / (1 + np.exp(-20 * rng.normal(0, 1, y.size)))                           # pure noise, extreme
    P = np.column_stack([good, loud])
    auc = lambda s: sf.aucs(y, s[:, None])[0]                                         # noqa: E731
    assert auc(sf.scale(P, "rank").mean(1)) > auc(P.mean(1))
