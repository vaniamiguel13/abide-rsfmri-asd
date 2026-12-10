import numpy as np
import pandas as pd

from abidefc import evaluation
from abidefc.evaluation import pseudo_labels


def test_pseudo_labels_per_site():
    p = np.array([.1, .2, .3, .9, .8, .4, .45, .5, .55, .6])
    sites = np.array(list("AAAAA") + list("BBBBB"))
    lab = pseudo_labels(p, sites, 0.2)
    assert lab.tolist() == [0, -1, -1, 1, -1, 0, -1, -1, -1, 1]


def test_cross_fitting_never_trains_on_own_pseudo_label_nor_true_test_labels(monkeypatch):
    n_tr, n_te = 20, 30
    meta = pd.DataFrame({"subject_id": [f"s{i}" for i in range(n_tr + n_te)],
                         "scanner_manufacturer": ["A"] * n_tr + ["B"] * 15 + ["C"] * 15})
    y = np.r_[np.tile([0, 1], n_tr // 2), np.tile([0, 1], n_te // 2)]
    train, test = np.arange(n_tr), np.arange(n_tr, n_tr + n_te)
    seen = []

    def fake_fold(series, meta, y2, groups, a, b, *args, **kw):
        assert not set(a) & set(b)                       # no scored session in its own training set
        assert set(y2[a]) <= {0, 1}
        seen.append((a, y2[a].copy()))
        return b, np.full((len(b), 2), 0.5)

    monkeypatch.setattr(evaluation, "_fold", fake_fold)
    p1 = np.linspace(0, 1, n_te)
    out = evaluation._pseudo_label_round(None, meta, y, meta.subject_id.to_numpy(), train, test, p1, 0.2,
                                         "x", "logreg", (0,), 3.0, "scanner_manufacturer", 1, None)
    assert out.shape == (n_te, 2)
    lab = pseudo_labels(p1, meta.scanner_manufacturer.to_numpy()[test], 0.2)
    for a, ya in seen:
        t = a[a >= n_tr] - n_tr
        np.testing.assert_array_equal(ya[a >= n_tr], lab[t])  # pseudo labels, not the true ones
