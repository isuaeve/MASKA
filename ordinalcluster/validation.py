"""Проверка входных данных библиотеки OrdinalCluster."""
from __future__ import annotations

import numpy as np


class OrdinalClusterError(ValueError):
    """Ошибка некорректных входных данных."""


def check_counts(K, name="K", allow_float=True):
    """Проверить матрицу кратностей (объекты x элементы домена).

    Кратности должны быть конечными и неотрицательными. Дробные значения
    допускаются (нормированные профили), если allow_float=True.
    """
    K = np.asarray(K, dtype=float)
    if K.ndim == 1:
        K = K[None, :]
    if K.ndim != 2:
        raise OrdinalClusterError(f"{name}: ожидается двумерная матрица, получено ndim={K.ndim}")
    if not np.all(np.isfinite(K)):
        raise OrdinalClusterError(f"{name}: содержит NaN/inf; пропуски задаются нулевыми кратностями")
    if np.any(K < 0):
        raise OrdinalClusterError(f"{name}: кратности мультимножества не могут быть отрицательными")
    if not allow_float and not np.allclose(K, np.round(K)):
        raise OrdinalClusterError(f"{name}: кратности должны быть целыми числами")
    return K


def check_blocks(blocks, h):
    """Проверить разбиение домена на группы признаков (критерии).

    blocks — список пар (start, stop) или список размеров шкал.
    Возвращает список пар (start, stop), покрывающих 0..h без пересечений.
    """
    if blocks is None:
        return [(0, h)]
    blocks = list(blocks)
    if len(blocks) == 0:
        raise OrdinalClusterError("blocks: пустой список")
    if all(np.isscalar(b) for b in blocks):
        sizes = [int(b) for b in blocks]
        out, s = [], 0
        for sz in sizes:
            if sz < 2:
                raise OrdinalClusterError("каждая шкала должна иметь не менее двух градаций")
            out.append((s, s + sz))
            s += sz
        blocks = out
    pos = 0
    for a, b in blocks:
        if a != pos or b <= a:
            raise OrdinalClusterError(f"blocks: неверный блок ({a},{b}); блоки должны идти подряд")
        pos = b
    if pos != h:
        raise OrdinalClusterError(f"blocks покрывают {pos} элементов, а домен содержит {h}")
    return [(int(a), int(b)) for a, b in blocks]


def check_weights(weights, size, name="weights"):
    if weights is None:
        return np.ones(size)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != size:
        raise OrdinalClusterError(f"{name}: ожидается {size} весов, получено {w.size}")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise OrdinalClusterError(f"{name}: веса должны быть конечными и неотрицательными")
    if np.all(w == 0):
        raise OrdinalClusterError(f"{name}: все веса нулевые")
    return w


def check_ratings(R, n_grades):
    """Проверить тензор оценок R[объект, эксперт, критерий].

    Пропуск обозначается NaN. Оценки — целые индексы градаций 0..h_s-1,
    где 0 — худшая градация, h_s-1 — лучшая.
    """
    R = np.asarray(R, dtype=float)
    if R.ndim != 3:
        raise OrdinalClusterError("R: ожидается тензор (объекты, эксперты, критерии)")
    m = R.shape[2]
    hs = np.broadcast_to(np.asarray(n_grades, dtype=int), (m,))
    for s in range(m):
        v = R[:, :, s]
        v = v[~np.isnan(v)]
        if v.size and (np.any(v < 0) or np.any(v >= hs[s]) or not np.allclose(v, np.round(v))):
            raise OrdinalClusterError(f"критерий {s}: оценки должны быть целыми 0..{hs[s]-1}")
    return R, [int(x) for x in hs]


def check_random_state(random_state):
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)
