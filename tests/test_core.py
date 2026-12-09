"""Тесты операций над мультимножествами, метрик, ранжирования, генератора и модификаций."""
import numpy as np
import pytest

import ordinalcluster as oc
from ordinalcluster.distances import wasserstein_reference
from ordinalcluster.validation import OrdinalClusterError


# ------------------------------------------------------------------ мультимножества
def test_multiset_operations():
    A = oc.Multiset([0, 0, 0, 4, 4])
    B = oc.Multiset([0, 0, 0, 3, 5])
    assert (A + B).counts.tolist() == [0, 0, 0, 7, 9]
    assert A.union(B).counts.tolist() == [0, 0, 0, 4, 5]
    assert A.intersection(B).counts.tolist() == [0, 0, 0, 3, 4]
    assert (A - B).counts.tolist() == [0, 0, 0, 1, 0]
    assert A.symmetric_difference(B).counts.tolist() == [0, 0, 0, 1, 1]
    assert A.cardinality == 8 and A.dimension == 2 and A.height == 4
    assert A.intersection(B).issubset(A)
    Z = A.union(B)
    assert (A.complement(Z) + A) == Z
    assert A.scale(2).counts.tolist() == [0, 0, 0, 8, 8]


def test_multiset_set_special_case():
    # для обычных множеств d11 — расстояние Фреше–Никодима–Ароншайна, d31 — Штейнхауса
    a, b = np.array([1, 1, 0, 0]), np.array([0, 1, 1, 0])
    assert oc.d1c(a, b) == 2
    assert oc.d3c(a, b) == pytest.approx(2 / 3)


def test_validation_errors():
    with pytest.raises(OrdinalClusterError):
        oc.Multiset([1, -1])
    with pytest.raises(OrdinalClusterError):
        oc.hyperscale_counts(np.full((2, 2, 1), 7.0), 5)


# ------------------------------------------------------------------ метрики
def test_metric_axioms_random():
    rng = np.random.default_rng(0)
    K = rng.integers(0, 4, size=(15, 9)).astype(float)
    K[:, [0, 3, 6]] += 1  # у каждого объекта есть оценки по каждому критерию
    blocks = [3, 3, 3]
    for metric in ["d11", "d31", "wasserstein", "tv", "ordinal_d11"]:
        D = oc.pairwise_distances(K, metric, blocks)
        assert np.allclose(D, D.T) and np.all(D >= -1e-12)
        # неравенство треугольника
        viol = D[:, None, :] > D[:, :, None] + D[None, :, :] + 1e-9
        assert not viol.any(), metric


def test_available_case_is_only_semimetric():
    """При полностью пропущенном критерии перенормировка весов (available-case)
    может нарушать неравенство треугольника — ограничение модификации 6."""
    a = np.array([1, 0, 0, 0.0])   # оценки только по 1-му критерию: худшая
    b = np.array([1, 0, 0, 1.0])   # 1-й: худшая, 2-й: лучшая
    c = np.array([0, 0, 0, 1.0])   # оценки только по 2-му критерию: лучшая
    dab = oc.distance(a, b, "wasserstein", [2, 2])
    dbc = oc.distance(b, c, "wasserstein", [2, 2])
    dac = oc.distance(a, c, "wasserstein", [2, 2])
    assert dab == 0 and dbc == 0 and dac == 1  # нет общих критериев -> расстояние 1
    assert dac > dab + dbc


def test_d31_d21_normalised():
    rng = np.random.default_rng(1)
    K = rng.integers(0, 5, size=(10, 5)).astype(float)
    for m in ["d21", "d31"]:
        D = oc.pairwise_distances(K, m)
        assert D.max() <= 1 + 1e-12


def test_wasserstein_matches_scipy():
    a, b = np.array([3, 0, 1, 0, 1.0]), np.array([0, 1, 0, 2, 2.0])
    ours = oc.distance(a, b, "wasserstein", [5])
    assert ours == pytest.approx(wasserstein_reference(a, b))


def test_order_counterexample():
    """d11 не различает «соседнюю» и «противоположную» градацию; W1 различает."""
    best, second, worst = [0, 0, 0, 0, 3.0], [0, 0, 0, 3, 0.0], [3, 0, 0, 0, 0.0]
    assert oc.distance(best, second, "d11") == oc.distance(best, worst, "d11") == 6
    assert oc.distance(best, second, "wasserstein", [5]) == pytest.approx(0.25)
    assert oc.distance(best, worst, "wasserstein", [5]) == pytest.approx(1.0)


def test_size_effect_counterexample():
    """Сумма двух одинаковых объектов далека от каждого из них по d11, но не по W1/TV."""
    A = np.array([0, 1, 2, 0.0])
    Y = A + A
    assert oc.distance(A, Y, "d11") == 3
    assert oc.distance(A, Y, "wasserstein", [4]) == 0
    assert oc.distance(A, Y, "tv", [4]) == 0


def test_missing_criterion_available_case():
    a = np.array([0, 2, 0, 0, 0, 0])  # нет оценок по второму критерию
    b = np.array([0, 2, 0, 1, 1, 0])
    assert oc.distance(a, b, "wasserstein", [3, 3]) == 0


def test_criterion_weights():
    a = np.array([1, 0, 0, 1.0])
    b = np.array([0, 1, 0, 1.0])
    assert oc.distance(a, b, "d11", [2, 2], [3, 1]) == 6


# ------------------------------------------------------------------ ранжирование
def test_lexicographic_equals_ideal_distance_on_complete_data():
    d = oc.make_group_ordinal(30, 5, 4, 5, random_state=3)
    K, blocks = d.counts()
    lex = oc.lexicographic_rank(K, blocks)
    dist, r = oc.reference_distance_rank(K, blocks, "d11", "ideal")
    # d1(A_max, A_i) = 2 Σ_s (n − k_i(q_s^1))
    n = 5
    k1 = sum(K[:, b - 1] for a, b in blocks)
    assert np.allclose(dist, 2 * (4 * n - k1))
    # первый уровень лексикографического правила совпадает с рангом по d1
    assert np.array_equal(oc.reference_distance_rank(K, blocks)[1],
                          np.unique(-lex.S1, return_inverse=True)[1] + 1)


def test_lexicographic_breaks_with_missing():
    """С пропусками d1(A_max,A) ≠ 2Σ(n−k1): сокращённое правило перестаёт быть верным."""
    d = oc.make_group_ordinal(30, 5, 4, 5, missing_rate=0.3, random_state=3)
    K, blocks = d.counts()
    dist, _ = oc.reference_distance_rank(K, blocks, "d11", "ideal", n_raters=5)
    k1 = sum(K[:, b - 1] for a, b in blocks)
    assert not np.allclose(dist, 2 * (4 * 5 - k1))


def test_dominance_and_agreement():
    K = np.array([[0, 0, 2.0], [0, 2, 0], [2, 0, 0]])
    score, rank = oc.dominance_rank(K, [3])
    assert rank.tolist() == [1, 2, 3]
    assert oc.rank_agreement([1, 2, 3], [1, 2, 3])["kendall_tau"] == pytest.approx(1)
    assert oc.tie_fraction([1, 1, 2]) == pytest.approx(1 / 3)


# ------------------------------------------------------------------ генератор
def test_generator_reproducible_and_parameters():
    a = oc.make_group_ordinal(40, 6, 5, 4, 3, noise=0.5, contradiction=0.2, missing_rate=0.1,
                              expert_group_size=(3, 5), random_state=42)
    b = oc.make_group_ordinal(40, 6, 5, 4, 3, noise=0.5, contradiction=0.2, missing_rate=0.1,
                              expert_group_size=(3, 5), random_state=42)
    assert np.array_equal(np.nan_to_num(a.ratings, nan=-1), np.nan_to_num(b.ratings, nan=-1))
    assert a.ratings.shape == (40, 6, 5)
    n_rated = (~np.isnan(a.ratings).all(axis=2)).sum(1)
    assert n_rated.max() <= 5
    K, blocks = a.counts()
    assert K.shape == (40, 20) and len(blocks) == 5
    assert set(np.unique(a.truth["cluster"])) == {0, 1, 2}


def test_long_format_roundtrip():
    d = oc.make_group_ordinal(8, 3, 2, 3, random_state=0)
    df = d.to_long()
    d2 = oc.GroupOrdinalData.from_long(df, scales={c: [0, 1, 2] for c in d.criterion_names})
    assert np.array_equal(d.counts()[0], d2.counts()[0])


# ------------------------------------------------------------------ кластеризация и сортировка
def test_clustering_recovers_clear_structure():
    from sklearn.metrics import adjusted_rand_score

    d = oc.make_group_ordinal(60, 7, 6, 5, 3, noise=0.3, random_state=0)
    K, blocks = d.counts()
    lab = oc.MultisetAgglomerative("wasserstein", "average", tie_break="lexicographic",
                                   n_clusters=3).fit_predict(K, blocks)
    assert adjusted_rand_score(d.truth["cluster"], lab) > 0.9
    pm = oc.MultisetPartitioning(3, "wasserstein", center="medoid", random_state=0).fit(K, blocks)
    assert adjusted_rand_score(d.truth["cluster"], pm.labels_) > 0.9


def test_lexicographic_tie_break_is_order_invariant():
    K = np.array([[2, 0, 0], [0, 2, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2.0]])
    perm = [4, 2, 0, 3, 1]
    m1 = oc.MultisetAgglomerative("d11", "average", tie_break="lexicographic", n_clusters=3).fit(K)
    m2 = oc.MultisetAgglomerative("d11", "average", tie_break="lexicographic", n_clusters=3).fit(K[perm])
    p1 = {frozenset(np.flatnonzero(m1.labels_ == t)) for t in range(3)}
    inv = {frozenset(np.array(perm)[list(np.flatnonzero(m2.labels_ == t))]) for t in range(3)}
    assert p1 == inv


def test_sorters_run():
    d = oc.make_group_ordinal(80, 5, 5, 5, 3, noise=0.5, random_state=1)
    K, blocks = d.counts()
    V = d.vote_counts()
    y = d.majority_class()
    for model in [oc.OrdinalMASKA(3), oc.CascadeMASKA(3, objective="d11")]:
        p = model.fit(K, blocks, V, y).predict(K)
        assert p.shape == (80,) and set(np.unique(p)) <= {0, 1, 2}
    p = oc.ProfileSorter().fit(K, blocks, y).predict(K)
    assert np.mean(p == y) > 0.7
