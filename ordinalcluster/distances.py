"""Метрики расстояния между мультимножествами.

Оригинальные метрики А.Б. Петровского (2004, формула (1); 2009, ч.1, формулы (2), (5)):
    D  = m(AΔB) = Σ_j w_j |k_A(x_j) − k_B(x_j)|
    d1c(A,B) = D^{1/c}                      — «основное» (типа Хемминга)
    d2c(A,B) = (D / m(Z))^{1/c}              — «полностью усреднённое», Z — максимальное
                                              мультимножество семейства, k_Z = max_A k_A
    d3c(A,B) = (D / m(A∪B))^{1/c}            — «локально усреднённое», d3c(∅,∅)=0
и индексы сходства (6): s1 = 1 − D/W, s2 = L/W, s3 = L/M.

Модифицированные (собственные) метрики модуля — см. раздел «Модификации» в отчёте:
    'wasserstein'  — W1 по накопленным частотам внутри каждого критерия, нормированное в [0,1];
    'ordinal_d11'  — L1 по накопленным абсолютным кратностям (порядковый аналог d11);
    'tv'           — полная вариация нормированных профилей (нормирование без учёта порядка).
    'dlambda'      — d_λ = (1 − λ)·W1 + λ·|n_A − n_B| / max(n_A, n_B) по каждому критерию:
                     профиль и мощность (число оценок) учитываются вместе, d_λ = 0 только при
                     совпадении всех кратностей; параметр lam (λ), по умолчанию 0,1.
Количественные меры сходства (De Cáceres, Legendre, He, 2013), единичные веса по умолчанию:
    'jaccard' — 1 − Σ min(a_j, b_j) / Σ max(a_j, b_j)  (тождественно совпадает с d31);
    'ochiai'  — 1 − Σ min(a_j, b_j) / √(n(A)·n(B))      (не является метрикой).
Пропуски: для нормированных метрик критерий, по которому у объекта нет ни одной оценки,
исключается из суммы, а веса оставшихся критериев перенормируются (available-case).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.distance import cdist

from .multisets import counts_to_profiles, cumulative_profiles
from .validation import check_blocks, check_counts, check_weights

ORIGINAL_METRICS = ("d11", "d21", "d31")
QUANTITATIVE_METRICS = ("jaccard", "ochiai")   # количественные меры сходства (De Cáceres и др., 2013)
MODIFIED_METRICS = ("wasserstein", "ordinal_d11", "tv", "dlambda")
ALL_METRICS = ORIGINAL_METRICS + QUANTITATIVE_METRICS + MODIFIED_METRICS


def element_weights(blocks, criterion_weights=None):
    """Развернуть веса критериев w_s в веса элементов домена w_j (одинаковые внутри блока)."""
    w_s = check_weights(criterion_weights, len(blocks), "criterion_weights")
    w = np.empty(blocks[-1][1])
    for s, (a, b) in enumerate(blocks):
        w[a:b] = w_s[s]
    return w


# ------------------------------------------------------------------------------
# Оригинальные метрики для пары мультимножеств
# ------------------------------------------------------------------------------
def D(a, b, w=None):
    """m(AΔB) = Σ w_j |k_A − k_B|."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    return float(np.sum(w * np.abs(a - b)))


def d1c(a, b, w=None, c=1):
    return D(a, b, w) ** (1.0 / c)


def d2c(a, b, Z, w=None, c=1):
    """d2c: Z — вектор кратностей максимального мультимножества семейства."""
    Z = np.asarray(Z, float)
    w = np.ones_like(Z) if w is None else np.asarray(w, float)
    mz = float(np.dot(w, Z))
    if mz == 0:
        return 0.0
    return (D(a, b, w) / mz) ** (1.0 / c)


def d3c(a, b, w=None, c=1):
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    M = float(np.sum(w * np.maximum(a, b)))
    if M == 0:
        return 0.0  # по определению d3c(∅,∅)=0
    return (D(a, b, w) / M) ** (1.0 / c)


def similarities(a, b, Z, w=None):
    """Индексы сходства (6): s1=1−D/W, s2=L/W, s3=L/M, W=m(Z)."""
    a, b, Z = (np.asarray(x, float) for x in (a, b, Z))
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    Dv = float(np.sum(w * np.abs(a - b)))
    L = float(np.sum(w * np.minimum(a, b)))
    M = float(np.sum(w * np.maximum(a, b)))
    W = float(np.dot(w, Z))
    return {"s1": 1 - Dv / W if W else 1.0, "s2": L / W if W else 0.0, "s3": L / M if M else 1.0}


# ------------------------------------------------------------------------------
# Матрицы расстояний (векторизованно)
# ------------------------------------------------------------------------------
def _weighted_l1(X, Y, w):
    return cdist(X, Y, metric="minkowski", p=1, w=w)


def cross_distances(X, Y, metric="d11", blocks=None, criterion_weights=None, c=1, Z=None,
                    positions=None, lam=0.1):
    """Матрица расстояний между строками X (n1×h) и Y (n2×h).

    metric: 'd11' | 'd21' | 'd31' (оригинальные, c — показатель степени, по умолчанию 1)
            'wasserstein' | 'ordinal_d11' | 'tv' (модифицированные).
    blocks: разбиение домена по критериям (для d-метрик влияет только на веса).
    Z: максимальное мультимножество для d2c; по умолчанию max по строкам X и Y.
    positions: для 'wasserstein' — список массивов координат градаций каждого
               критерия (основная метрика на шкале); по умолчанию 0,1,...,h_s−1.
    """
    X = check_counts(X, "X")
    Y = check_counts(Y, "Y")
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X и Y заданы над разными доменами")
    h = X.shape[1]
    blocks = check_blocks(blocks, h)
    w = element_weights(blocks, criterion_weights)

    if metric in ORIGINAL_METRICS:
        Dm = _weighted_l1(X, Y, w)
        if metric == "d11":
            out = Dm
        elif metric == "d21":
            if Z is None:
                Z = np.maximum(X.max(axis=0), Y.max(axis=0))
            mz = float(np.dot(w, Z))
            out = Dm / mz if mz > 0 else np.zeros_like(Dm)
        else:  # d31: m(A∪B) = (m(A)+m(B)+D)/2, т.к. max(a,b) = (a+b+|a−b|)/2
            mx, my = X @ w, Y @ w
            M = (mx[:, None] + my[None, :] + Dm) / 2.0
            with np.errstate(invalid="ignore", divide="ignore"):
                out = np.where(M > 0, Dm / np.where(M > 0, M, 1), 0.0)
        return out ** (1.0 / c) if c != 1 else out

    if metric in QUANTITATIVE_METRICS:
        # формула (1) статьи: d_J = 1 − I/U (совпадает с d31), d_O = 1 − I/√(n(A)·n(B))
        mx, my = X @ w, Y @ w
        Dm = _weighted_l1(X, Y, w)
        inter = (mx[:, None] + my[None, :] - Dm) / 2.0     # Σ w·min(a, b)
        if metric == "jaccard":
            union = (mx[:, None] + my[None, :] + Dm) / 2.0  # Σ w·max(a, b)
            den = union
        else:
            den = np.sqrt(mx[:, None] * my[None, :])
        both_empty = (mx[:, None] == 0) & (my[None, :] == 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, 1.0 - inter / np.where(den > 0, den, 1), 1.0)
        return np.where(both_empty, 0.0, np.clip(out, 0.0, 1.0))

    if metric not in MODIFIED_METRICS:
        raise ValueError(f"неизвестная метрика {metric!r}; доступны {ALL_METRICS}")

    w_s = check_weights(criterion_weights, len(blocks), "criterion_weights")
    num = np.zeros((X.shape[0], Y.shape[0]))
    den = np.zeros_like(num)
    if metric == "wasserstein":
        # формула (2) статьи: W1 по накопленным долям, нормированное на (h − 1)
        FX, cbl = cumulative_profiles(X, blocks, normalize=True)
        FY, _ = cumulative_profiles(Y, blocks, normalize=True)
        for s, (a, b) in enumerate(cbl):
            hs = blocks[s][1] - blocks[s][0]
            pos = np.arange(hs, dtype=float) if positions is None else np.asarray(positions[s], float)
            gaps = np.diff(pos)
            span = pos[-1] - pos[0]
            Ds = cdist(FX[:, a:b], FY[:, a:b], metric="minkowski", p=1, w=gaps) / span
            ok = ~np.isnan(Ds)
            num += w_s[s] * np.where(ok, Ds, 0.0)
            den += w_s[s] * ok
    elif metric == "dlambda":
        # формула (3) статьи: d_λ = (1 − λ)·W1 + λ·|n(A) − n(B)| / max(n(A), n(B))
        # форма (W1 по профилю) и мощность (число оценок) по каждому критерию; критерий без
        # оценок у обоих объектов даёт 0, у одного из них — форма 1 и мощность 1
        FX, cbl = cumulative_profiles(X, blocks, normalize=True)
        FY, _ = cumulative_profiles(Y, blocks, normalize=True)
        out = np.zeros_like(num)
        for s, (a, b) in enumerate(cbl):
            hs = blocks[s][1] - blocks[s][0]
            shape = cdist(np.nan_to_num(FX[:, a:b]), np.nan_to_num(FY[:, a:b]), "cityblock") / (hs - 1)
            nx = X[:, blocks[s][0]:blocks[s][1]].sum(1)
            ny = Y[:, blocks[s][0]:blocks[s][1]].sum(1)
            ex, ey = (nx == 0)[:, None], (ny == 0)[None, :]
            shape = np.where(ex & ey, 0.0, np.where(ex | ey, 1.0, shape))
            mx_ = np.maximum(nx[:, None], ny[None, :])
            with np.errstate(invalid="ignore", divide="ignore"):
                card = np.where(mx_ > 0, np.abs(nx[:, None] - ny[None, :]) / np.where(mx_ > 0, mx_, 1), 0.0)
            out += w_s[s] * ((1 - lam) * shape + lam * card)
        return out / w_s.sum()
    elif metric == "tv":
        PX, PY = counts_to_profiles(X, blocks), counts_to_profiles(Y, blocks)
        for s, (a, b) in enumerate(blocks):
            Ds = cdist(PX[:, a:b], PY[:, a:b], metric="cityblock") / 2.0
            ok = ~np.isnan(Ds)
            num += w_s[s] * np.where(ok, Ds, 0.0)
            den += w_s[s] * ok
    else:  # ordinal_d11 — без нормирования, аналог d11 по накопленным кратностям
        CX, cbl = cumulative_profiles(X, blocks, normalize=False)
        CY, _ = cumulative_profiles(Y, blocks, normalize=False)
        out = np.zeros_like(num)
        for s, (a, b) in enumerate(cbl):
            out += w_s[s] * cdist(CX[:, a:b], CY[:, a:b], metric="cityblock")
            # разница общего числа оценок по критерию (масса) также учитывается
            tx = X[:, blocks[s][0]:blocks[s][1]].sum(1)
            ty = Y[:, blocks[s][0]:blocks[s][1]].sum(1)
            out += w_s[s] * np.abs(tx[:, None] - ty[None, :])
        return out

    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    if np.any(den == 0):
        warnings.warn("у некоторых пар объектов нет общих оценённых критериев; расстояние принято 1")
        out = np.where(den == 0, 1.0, out)
    return out


def pairwise_distances(K, metric="d11", blocks=None, criterion_weights=None, c=1, Z=None,
                       positions=None, lam=0.1):
    """Квадратная матрица попарных расстояний между объектами (строками K)."""
    Dm = cross_distances(K, K, metric, blocks, criterion_weights, c, Z, positions, lam)
    Dm = (Dm + Dm.T) / 2.0
    np.fill_diagonal(Dm, 0.0)
    return Dm


def distance(a, b, metric="d11", blocks=None, criterion_weights=None, c=1, Z=None, positions=None,
             lam=0.1):
    """Расстояние между двумя мультимножествами (векторами кратностей)."""
    return float(cross_distances(np.atleast_2d(a), np.atleast_2d(b), metric, blocks,
                                 criterion_weights, c, Z, positions, lam)[0, 0])


def wasserstein_reference(a, b, positions=None):
    """Эталонная реализация W1 через scipy.stats для одного критерия (для тестов).

    a, b — векторы кратностей градаций одного критерия.
    """
    from scipy.stats import wasserstein_distance

    a, b = np.asarray(a, float), np.asarray(b, float)
    pos = np.arange(a.size, dtype=float) if positions is None else np.asarray(positions, float)
    return wasserstein_distance(pos, pos, a, b) / (pos[-1] - pos[0])
