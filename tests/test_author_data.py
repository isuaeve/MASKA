"""Этап 5. Проверка внутренней согласованности авторских таблиц и корректности
оригинальных алгоритмов на примерах из статей Петровского (2009)."""
import numpy as np
import pandas as pd
import pytest

from ordinalcluster import MASKA, hyperscale_counts, petrovsky_hierarchical, enumerate_tie_branches
from ordinalcluster.datasets import (EXPECTED_FINAL_2CLUSTERS_2009, EXPECTED_HIERARCHY_2009,
                                     EXPECTED_MASKA_EX1, EXPECTED_MASKA_EX2, load_petrovsky_table1,
                                     load_petrovsky_table2, load_petrovsky_table3, load_petrovsky_table4,
                                     load_petrovsky_table5, load_petrovsky_table6, load_petrovsky_table7,
                                     load_petrovsky_table8, load_petrovsky_table9, load_petrovsky_table10,
                                     load_petrovsky_table10_reported, petrovsky_versions_as_data)
from ordinalcluster.distances import pairwise_distances
from ordinalcluster.sorting import best_split

A = [f"A{i}" for i in range(1, 11)]


# ------------------------------------------------------------------ согласованность таблиц
def test_table2_is_multiset_of_table1():
    Q = load_petrovsky_table1().to_numpy()
    L = load_petrovsky_table2().to_numpy()
    rebuilt = np.stack([(Q == g).sum(1) for g in range(1, 6)], axis=1)
    assert np.array_equal(rebuilt, L)


def test_table4_and_table5_from_table3():
    t3 = load_petrovsky_table3()
    t4 = load_petrovsky_table4()
    crit = [f"Q{s}" for s in range(1, 9)]
    Q = t3[crit].to_numpy()
    L4 = np.stack([(Q == g).sum(1) for g in range(1, 6)], axis=1)
    assert np.array_equal(L4, t4[[f"x{j}" for j in range(1, 6)]].to_numpy())
    R = Q.reshape(10, 2, 8) - 1
    K, blocks = hyperscale_counts(R, 5)
    t5 = load_petrovsky_table5()
    diff = [(A[i], t5.columns[j]) for i, j in zip(*np.nonzero(K != t5.to_numpy()))]
    # Единственное расхождение в статье: у A9 по Q8 обе оценки в Табл. 3 равны «2»,
    # а в Табл. 5 (и далее в Табл. 8, 9) записано x83=2 вместо x82=2.
    assert diff == [("A9", "x82"), ("A9", "x83")]


def test_object_A1_sum_of_versions():
    # с.8 ч.1: A1 = A1(1) + A1(2) = {0,0,0,7,9}
    t4 = load_petrovsky_table4()
    a1 = t4[t4.object == "A1"][[f"x{j}" for j in range(1, 6)]].to_numpy().sum(0)
    assert a1.tolist() == [0, 0, 0, 7, 9]


def test_table6_sorting_attributes_and_table7():
    t6 = load_petrovsky_table6()
    assert np.array_equal(t6.ra, t6.x4 + t6.x5)
    assert np.array_equal(t6.rb, t6.x1 + t6.x2 + t6.x3)
    is_a = t6.ra > t6.rb
    t7 = load_petrovsky_table7()
    assert np.array_equal(t6[is_a].sum().to_numpy(), t7.loc["Ya"].to_numpy())
    assert np.array_equal(t6[~is_a].sum().to_numpy(), t7.loc["Yb"].to_numpy())


def test_table8_and_table9():
    t5, t8, t9 = load_petrovsky_table5(), load_petrovsky_table8(), load_petrovsky_table9()
    assert np.array_equal(t8[t5.columns].to_numpy(), t5.to_numpy())
    is_a = t8.ra >= t8.rb
    assert np.array_equal(t8[is_a].sum().to_numpy(), t9.loc["Ya"].to_numpy())
    assert np.array_equal(t8[~is_a].sum().to_numpy(), t9.loc["Yb"].to_numpy())


def test_versions_container():
    d = petrovsky_versions_as_data()
    K, _ = d.counts()
    assert np.sum(K != load_petrovsky_table5().to_numpy()) == 2  # опечатка A9/Q8, см. выше
    assert np.array_equal(d.vote_counts()[:, ::-1], load_petrovsky_table8()[["ra", "rb"]].to_numpy())


# ------------------------------------------------------------------ иерархическая кластеризация
def test_author_hierarchy_is_valid_execution():
    """Последовательность объединений автора (с.11–12) — допустимое выполнение алгоритма:
    на каждом шаге авторская пара входит в число ближайших, расстояния и мультимножества
    кластеров совпадают."""
    K = load_petrovsky_table2().to_numpy(float)
    names = {}
    step = [0]

    def chooser(pairs):
        if step[0] >= len(EXPECTED_HIERARCHY_2009):
            return 0
        exp = EXPECTED_HIERARCHY_2009[step[0]]
        want = set(exp[1])
        nm = lambda c: names.get(c, f"A{c+1}")
        for k, (u, v) in enumerate(pairs):
            if {nm(u), nm(v)} == want:
                return k
        raise AssertionError(f"шаг {exp[0]}: пара автора не среди ближайших {pairs}")

    from ordinalcluster.clustering import MultisetAgglomerative

    class Guided(MultisetAgglomerative):
        def _choose(self, pairs, members, D):
            k = chooser(pairs)
            if step[0] < len(EXPECTED_HIERARCHY_2009):
                names[10 + step[0]] = EXPECTED_HIERARCHY_2009[step[0]][0]
            step[0] += 1
            return k

    m = Guided(metric="d11", linkage="aggregate", aggregation="sum").fit(K)
    for st, exp in zip(m.steps_, EXPECTED_HIERARCHY_2009):
        assert st.distance == exp[2]
        assert tuple(m.Y_[st.new_id].astype(int)) == exp[3]
    lab = m.labels_at(2)
    got = {tuple(f"A{i+1}" for i in np.flatnonzero(lab == t)) for t in np.unique(lab)}
    assert got == {tuple(c) for c in EXPECTED_FINAL_2CLUSTERS_2009}


def test_author_reported_distances():
    K = load_petrovsky_table2().to_numpy(float)
    D = pairwise_distances(K, "d11")
    assert D[0, 5] == 0          # d11(A1,A6)=0
    assert D[3, 7] == 2          # d11(A4,A8)=2
    assert D[1, 6] == 4 and D[6, 8] == 4  # d11(A2,A7)=d11(A7,A9)=4 — равные пары
    assert D[1, 2] == 8          # d11(A2,A3)=8


def test_tie_at_step3_and_branching():
    K = load_petrovsky_table2().to_numpy(float)
    m = petrovsky_hierarchical(K, tie_break="first")
    assert m.steps_[2].n_tied == 2
    # Вывод автора: при выборе A2,A7 разбиение то же — подтверждается для этой ветви
    lab = m.labels_at(2)
    got = {tuple(f"A{i+1}" for i in np.flatnonzero(lab == t)) for t in np.unique(lab)}
    assert got == {tuple(c) for c in EXPECTED_FINAL_2CLUSTERS_2009}
    # Но полный перебор ветвлений даёт и другое разбиение (находка этапа 6)
    parts, nb, truncated = enumerate_tie_branches(K, 2)
    assert not truncated
    assert len(parts) == 2


# ------------------------------------------------------------------ МАСКА
def test_maska_example1():
    t6 = load_petrovsky_table6()
    K = t6[[f"x{j}" for j in range(1, 6)]].to_numpy(float)
    V = t6[["ra", "rb"]].to_numpy(float)
    m = MASKA(objective="d11").fit(K, [5], V, La=[0], value_names=[f"x{j}" for j in range(1, 6)])
    assert tuple(f"A{i+1}" for i in np.flatnonzero(m.is_a_)) == EXPECTED_MASKA_EX1["class_a"]
    assert m.d_star_ == EXPECTED_MASKA_EX1["d_RaRb"]
    sp = m.splits_[0]
    assert tuple(f"x{j+1}" for j in sp.Ja) == EXPECTED_MASKA_EX1["Qa"]
    assert sp.value == EXPECTED_MASKA_EX1["d_QaQb"]
    assert sp.n_optimal == 2  # второе оптимальное разбиение {x2..x5}|{x1} — не отмечено автором


def test_maska_example2_values_and_reproducibility():
    t9 = load_petrovsky_table9()
    Ya, Yb = t9.loc["Ya"].to_numpy(float), t9.loc["Yb"].to_numpy(float)
    assert abs(Ya[-2] - Yb[-2]) + abs(Ya[-1] - Yb[-1]) == EXPECTED_MASKA_EX2["d_RaRb"]
    reproduced = 0
    for s in range(8):
        a, b = 5 * s, 5 * s + 5
        Ja_n, _, d = EXPECTED_MASKA_EX2["per_criterion"][f"Q{s+1}"]
        Ja = [int(x[2]) - 1 for x in Ja_n]
        Jb = [j for j in range(5) if j not in Ja]
        qa = (Ya[a:b][Ja].sum(), Yb[a:b][Ja].sum())
        qb = (Ya[a:b][Jb].sum(), Yb[a:b][Jb].sum())
        assert abs(qa[0] - qb[0]) + abs(qa[1] - qb[1]) == d  # арифметика автора верна
        opt = best_split(Ya[a:b], Yb[a:b], "d11", "threshold")[4]
        reproduced += any((c[4], c[5]) == (qa, qb) for c in opt)
    assert reproduced == 7  # Q3: автор указал 12, но разбиение {x32..x35}|{x31} даёт 16


def test_table10_reproduced_by_contrast():
    t10 = load_petrovsky_table10()
    rep = load_petrovsky_table10_reported()
    sizes = [3, 3, 3, 4, 4, 3]
    idx, pos = [], 0
    for h in sizes:
        idx += list(range(pos + h - 1, pos - 1, -1))  # x_s1 — лучшая -> переворот
        pos += h
    Ya = t10.loc["Ya"].to_numpy(float)
    Yb = t10.loc["Yb"].to_numpy(float)
    Ya2 = np.concatenate([Ya[idx], Ya[-2:]])
    Yb2 = np.concatenate([Yb[idx], Yb[-2:]])
    m = MASKA(objective="contrast").fit_aggregated(Ya2, Yb2, sizes, [0], [1])
    assert m.d_star_ == 591
    got = {sp.criterion: sp for sp in m.splits_}
    for s in range(6):
        assert got[s].value == rep.d11_reported[s]
        assert abs(got[s].V - rep.d11_reported[s] / 591) < 1e-12
    # V_s в таблице: все совпадают до 0.001, кроме Q3 (0.517 вместо 0.513 — опечатка)
    diffs = [abs(got[s].V - rep.Vs_reported[s]) for s in range(6)]
    assert [d < 1e-3 for d in diffs] == [True, True, False, True, True, True]
    assert got[5].n_optimal == 3  # Q6: «задача (15) не имела оптимального решения»
    # формула d11 из (5) дала бы иные (большие) значения
    m11 = MASKA(objective="d11").fit_aggregated(Ya2, Yb2, sizes, [0], [1])
    assert all(sp.value > rep.d11_reported[sp.criterion] for sp in m11.splits_)
