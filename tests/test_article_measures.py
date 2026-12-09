"""Проверка утверждений статьи о мерах Жаккара, Отиаи, W1, d_ord и d_λ."""
import numpy as np
import pytest

import ordinalcluster as oc
from ordinalcluster.datasets import load_petrovsky_table2

A4 = np.array([0, 1, 1, 3, 3.])   # объект A4 из Табл. 2 статьи Петровского (2009, ч. 1)
A8 = np.array([0, 1, 2, 3, 2.])   # объект A8


def test_jaccard_equals_d31_everywhere():
    K = load_petrovsky_table2().to_numpy(float)
    assert np.allclose(oc.pairwise_distances(K, "jaccard"), oc.pairwise_distances(K, "d31"))
    rng = np.random.default_rng(0)
    R = rng.integers(0, 4, size=(30, 12)).astype(float)
    assert np.allclose(oc.pairwise_distances(R, "jaccard", [4, 4, 4]), oc.pairwise_distances(R, "d31", [4, 4, 4]))


def test_illustrative_example_by_hand():
    # I = Σmin = 7, U = Σmax = 9, d11 = U − I = 2
    assert oc.distance(A4, A8, "d11") == 2
    assert oc.distance(A4, A8, "jaccard") == pytest.approx(2 / 9)
    assert oc.distance(A4, A8, "d31") == pytest.approx(2 / 9)
    assert oc.distance(A4, A8, "ochiai") == pytest.approx(1 / 8)          # = d11 / (2n), n = 8
    assert oc.distance(A4, A8, "wasserstein", [5]) == pytest.approx(1 / 16)
    assert oc.distance(A4, A8, "ordinal_d11", [5]) == 2
    assert oc.distance(A4, A8, "dlambda", [5], lam=0.1) == pytest.approx(0.9 / 16)
    # объект, оценённый дважды (две одинаковые версии)
    assert oc.distance(A4, 2 * A4, "wasserstein", [5]) == 0
    assert oc.distance(A4, 2 * A4, "dlambda", [5], lam=0.1) == pytest.approx(0.05)
    assert oc.distance(A4, 2 * A4, "jaccard") == pytest.approx(0.5)
    assert oc.distance(A4, 2 * A4, "ochiai") == pytest.approx(1 - 8 / np.sqrt(128))


def test_ochiai_is_not_a_metric():
    A, B, C = np.array([1, 0.]), np.array([1, 1.]), np.array([0, 1.])
    assert oc.distance(A, C, "ochiai") == 1
    assert oc.distance(A, B, "ochiai") + oc.distance(B, C, "ochiai") == pytest.approx(2 - np.sqrt(2))


def test_empty_conventions():
    z, a = np.zeros(3), np.array([1, 0, 0.])
    for m in ("jaccard", "ochiai"):
        assert oc.distance(z, z, m) == 0 and oc.distance(z, a, m) == 1
    assert oc.distance(z, a, "dlambda", [3], lam=0.3) == pytest.approx(1.0)


def test_dlambda_is_metric_and_separates_cardinality():
    rng = np.random.default_rng(3)
    K = rng.integers(0, 3, size=(25, 8)).astype(float)
    K = np.vstack([K, 2 * K[:3]])
    D = oc.pairwise_distances(K, "dlambda", [4, 4], lam=0.1)
    assert not (D[:, None, :] > D[:, :, None] + D[None, :, :] + 1e-12).any()
    for i in range(3):
        assert D[i, 25 + i] > 0                                   # различает A и 2A
        assert oc.pairwise_distances(K, "wasserstein", [4, 4])[i, 25 + i] == 0


def test_cardinality_term_identity():
    M = lambda x, y: 1 - min(x, y) / max(x, y)
    for x, y, z in [(1, 2, 5), (3, 3, 7), (2, 6, 9)]:
        assert M(x, z) == pytest.approx(M(x, y) + M(y, z) - M(x, y) * M(y, z))


def test_equal_cardinality_proportionality():
    """При равном числе оценок Отиаи = d11/(2n), d31 монотонна по d11."""
    d = oc.make_group_ordinal(20, 5, 3, 5, random_state=1, contradiction=0.0)
    K, bl = d.counts()
    n = K.sum(1)[0]
    assert np.allclose(oc.pairwise_distances(K, "ochiai", bl), oc.pairwise_distances(K, "d11", bl) / (2 * n))


def test_maska_objectives_on_author_example1():
    from ordinalcluster.datasets import load_petrovsky_table6
    t6 = load_petrovsky_table6()
    K = t6[[f"x{j}" for j in range(1, 6)]].to_numpy(float)
    V = t6[["ra", "rb"]].to_numpy(float)
    for obj in ("d11", "jaccard", "ochiai", "agreement"):
        m = oc.MASKA(objective=obj, partitions="threshold").fit(K, [5], V, La=[0])
        assert m.splits_[0].Ja == (3, 4)          # Q_a* = {x4, x5} при любой мере
