import numpy as np
from nilearn.connectome import vec_to_sym_matrix

from abidefc.features import TangentFC, TangentNetwork


def test_network_means_match_matrix_blocks():
    rng = np.random.default_rng(0)
    series = [rng.standard_normal((6, 80)) for _ in range(8)]
    nets = ["A", "A", "B", "B", "C", "C"]
    X = TangentNetwork(nets).fit(series, None).transform(series, None)
    V = TangentFC().fit(series, None).transform(series, None)
    M = vec_to_sym_matrix(V, diagonal=np.zeros((len(V), 6)))
    f = TangentNetwork(nets).fit(series, None)
    i = f.pairs_.index("A - B")
    assert X.shape == (8, 12)
    np.testing.assert_allclose(X[:, i], M[:, 0:2, 2:4].mean((1, 2)))
    j = f.pairs_.index("C - C")
    np.testing.assert_allclose(X[:, 6 + j], np.abs(M[:, 5, 4]))
