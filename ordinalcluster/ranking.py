"""Ранжирование многопризнаковых объектов, представленных мультимножествами.

Оригинальный метод (Петровский, 2004, разд.5, формулы (4)–(6)):
  идеальный объект A_max = {n∘q_s^1} (все эксперты поставили лучшие оценки), антиидеальный
  A_min = {n∘q_s^{h_s}}; A_i лучше A_j, если d1(A_max, A_i) < d1(A_max, A_j) (6).
  При полных данных d1(A_max, A_i) = 2·Σ_s w_s (n − k_i(q_s^1)), поэтому ранжирование
  сводится к сравнению взвешенных сумм лучших оценок S^1 = Σ_s w_s k(q_s^1); равенства
  разрешаются последовательно по S^2 (вторые оценки), S^3 и т.д. (лексикографически).

Модификации (собственные; ARAMIS — более поздний метод самого Петровского, приводится
как аналог, а не как собственная разработка):
  * reference_distance_rank с произвольной метрикой (в т.ч. при пропусках);
  * relative_closeness_rank — относительная близость d(A_min,A)/(d(A_max,A)+d(A_min,A));
  * wasserstein_rank — W1 до идеала по нормированным профилям;
  * dominance_rank — стохастическое доминирование первого порядка по каждому критерию
    (частичный порядок) и счёт Коупленда.
Соглашение: в каждом блоке градации упорядочены от худшей (индекс 0) к лучшей.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, rankdata

from .distances import cross_distances
from .multisets import cumulative_profiles
from .validation import check_blocks, check_counts, check_weights


def _rank_from_keys(keys, higher_is_better=True):
    """Плотный ранг (1 — лучший) по кортежам ключей; равные кортежи — равный ранг."""
    keys = [tuple(k) for k in keys]
    uniq = sorted(set(keys), reverse=higher_is_better)
    pos = {k: r + 1 for r, k in enumerate(uniq)}
    return np.array([pos[k] for k in keys])


def ideal_objects(blocks, n_raters):
    """Мультимножества A_max и A_min (4), (5) для заданного числа экспертов n."""
    h = blocks[-1][1]
    amax = np.zeros(h)
    amin = np.zeros(h)
    for a, b in blocks:
        amax[b - 1] = n_raters
        amin[a] = n_raters
    return amax, amin


def lexicographic_rank(K, blocks, criterion_weights=None):
    """Оригинальное правило Петровского: S^b = Σ_s w_s k(q_s^b), b=1 — лучшая оценка.

    Возвращает DataFrame со столбцами S1..S_H и рангом (1 — лучший). Если у критерия
    меньше b градаций, k(q_s^b)=0 (как указано в статье).
    """
    K = check_counts(K)
    blocks = check_blocks(blocks, K.shape[1])
    w = check_weights(criterion_weights, len(blocks))
    H = max(b - a for a, b in blocks)
    S = np.zeros((K.shape[0], H))
    for s, (a, b) in enumerate(blocks):
        blk = K[:, a:b][:, ::-1]  # от лучшей к худшей
        S[:, : b - a] += w[s] * blk
    rank = _rank_from_keys(S)
    df = pd.DataFrame(S, columns=[f"S{j+1}" for j in range(H)])
    df["rank"] = rank
    return df


def reference_distance_rank(K, blocks, metric="d11", reference="ideal", n_raters=None,
                            criterion_weights=None):
    """Ранжирование по расстоянию до идеального (меньше — лучше) или антиидеального
    (больше — лучше) объекта. n_raters — число экспертов в A_max/A_min; по умолчанию —
    максимальное число оценок объекта по критерию в данных."""
    K = check_counts(K)
    blocks = check_blocks(blocks, K.shape[1])
    if n_raters is None:
        n_raters = max(K[:, a:b].sum(1).max() for a, b in blocks)
    amax, amin = ideal_objects(blocks, n_raters)
    ref = amax if reference == "ideal" else amin
    d = cross_distances(K, ref[None, :], metric, blocks, criterion_weights)[:, 0]
    if reference == "ideal":
        return d, rankdata(d, method="dense").astype(int)
    return d, rankdata(-d, method="dense").astype(int)


def relative_closeness_rank(K, blocks, metric="d11", n_raters=None, criterion_weights=None):
    """Относительная близость c = d(A_min,A)/(d(A_max,A)+d(A_min,A)) — больше лучше.
    Аналог процедуры ARAMIS (Петровский) / TOPSIS."""
    dmax, _ = reference_distance_rank(K, blocks, metric, "ideal", n_raters, criterion_weights)
    dmin, _ = reference_distance_rank(K, blocks, metric, "anti", n_raters, criterion_weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(dmax + dmin > 0, dmin / (dmax + dmin), 0.5)
    return c, rankdata(-np.round(c, 12), method="dense").astype(int)


def wasserstein_rank(K, blocks, criterion_weights=None, positions=None):
    """W1-расстояние до идеала по нормированным профилям (меньше — лучше).

    При равномерной основной метрике равно Σ_s w̃_s (1 − средний нормированный балл_s),
    т.е. эквивалентно ранжированию по средней порядковой позиции — это сознательное
    допущение о равных «расстояниях» между соседними градациями (см. отчёт)."""
    K = check_counts(K)
    blocks = check_blocks(blocks, K.shape[1])
    amax, _ = ideal_objects(blocks, 1)
    d = cross_distances(K, amax[None, :], "wasserstein", blocks, criterion_weights,
                        positions=positions)[:, 0]
    return d, rankdata(np.round(d, 12), method="dense").astype(int)


def dominance_matrix(K, blocks, tol=1e-12):
    """D[i,j]=True, если A_i стохастически доминирует A_j по каждому критерию:
    F_i,s(e) <= F_j,s(e) для всех градаций e (меньше массы на худших оценках) и
    хотя бы одно неравенство строгое. Критерии без оценок у одного из объектов
    не учитываются."""
    F, cbl = cumulative_profiles(K, blocks, normalize=True)
    n = F.shape[0]
    Dm = np.zeros((n, n), bool)
    for i in range(n):
        diff = F[i][None, :] - F  # <=0 везде => i доминирует
        ok = ~np.isnan(diff)
        le = np.all(np.where(ok, diff <= tol, True), axis=1)
        lt = np.any(np.where(ok, diff < -tol, False), axis=1)
        Dm[i] = le & lt
    np.fill_diagonal(Dm, False)
    return Dm


def dominance_rank(K, blocks, criterion_weights=None):
    """Счёт Коупленда по отношению доминирования; равенства — по W1 до идеала."""
    Dm = dominance_matrix(K, blocks)
    score = Dm.sum(1) - Dm.sum(0)
    w1, _ = wasserstein_rank(K, blocks, criterion_weights)
    keys = list(zip(score, -np.round(w1, 12)))
    return score, _rank_from_keys(keys)


def rank_agreement(rank_a, rank_b):
    """Согласованность двух ранжирований: τ_b Кендалла и ρ Спирмена (1 — полное совпадение)."""
    tau = kendalltau(rank_a, rank_b).statistic
    rho = spearmanr(rank_a, rank_b).statistic
    return {"kendall_tau": float(tau), "spearman_rho": float(rho)}


def tie_fraction(rank):
    """Доля пар объектов с одинаковым рангом (нестрогость ранжирования)."""
    r = np.asarray(rank)
    n = r.size
    same = (r[:, None] == r[None, :]).sum() - n
    return same / (n * (n - 1)) if n > 1 else 0.0
