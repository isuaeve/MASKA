"""Алгоритмы кластеризации многопризнаковых объектов, представленных мультимножествами.

Оригинальные алгоритмы (Петровский, 2009, ч.1, разд.3):
  * иерархическая кластеризация (шаги 1–5, условие (7)); кластер представлен
    мультимножеством Y_r = Y_u + Y_v (или ∪, ∩); расстояния пересчитываются между
    агрегированными мультимножествами — linkage='aggregate';
  * разрешение равенств по критерию компактности (шаги 3.1–3.2, функционал (8)) —
    tie_break='compactness';
  * неиерархическая кластеризация (шаги 1–3, центр кластера (9), функционал (10)).

Модификации (собственные):
  * детерминированное разрешение равенств tie_break='lexicographic' (не зависит от
    порядка создания кластеров) и полный перебор ветвлений enumerate_tie_branches;
  * связи 'single'/'complete'/'average' по матрице расстояний между объектами
    (Lance–Williams), устраняющие зависимость расстояния от размера кластера;
  * центр 'profile' — нормированный профиль кластера для неиерархического метода.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .distances import cross_distances, element_weights, pairwise_distances
from .multisets import aggregate
from .validation import check_blocks, check_counts, check_random_state

_TOL = 1e-9


@dataclass
class MergeStep:
    step: int
    left: int
    right: int
    distance: float
    new_id: int
    members: tuple
    n_tied: int
    tied_pairs: list = field(default_factory=list)


def _name(i, n):
    return f"A{i+1}" if i < n else f"C{i+1}"


class MultisetAgglomerative:
    """Агломеративная кластеризация мультимножеств.

    Параметры
    ---------
    metric : 'd11' | 'd21' | 'd31' | 'wasserstein' | 'ordinal_d11' | 'tv'
    linkage : 'aggregate' — оригинальный способ Петровского: расстояние между
              мультимножествами-представителями кластеров Y (сумма/∪/∩);
              'single' | 'complete' | 'average' — модифицированные связи по
              матрице попарных расстояний объектов.
    aggregation : 'sum' | 'union' | 'intersection' (для linkage='aggregate').
    tie_break : 'first' — первая пара в порядке создания кластеров (поведение
                «по умолчанию» реализации без доп. правил);
                'last' — последняя такая пара;
                'compactness' — критерий компактности (8) Петровского, затем 'first';
                'lexicographic' — пара с наименьшими индексами объектов-участников;
                'random' — случайный выбор (random_state);
                callable(list_of_pairs) -> index — пользовательское правило.
    n_clusters : число кластеров, на котором останавливается построение
                 (по умолчанию 1 — полное дерево).
    """

    def __init__(self, metric="d11", linkage="aggregate", aggregation="sum", tie_break="first",
                 n_clusters=1, blocks=None, criterion_weights=None, random_state=None,
                 compactness_metric=None):
        self.metric = metric
        self.linkage = linkage
        self.aggregation = aggregation
        self.tie_break = tie_break
        self.n_clusters = n_clusters
        self.blocks = blocks
        self.criterion_weights = criterion_weights
        self.random_state = random_state
        self.compactness_metric = compactness_metric

    # ------------------------------------------------------------------
    def _dist_rows(self, Y_new, Y_others):
        """Расстояния от нового агрегированного мультимножества до других."""
        m = "d11" if self.metric == "d21" else self.metric  # d21 хранится как d11 (см. fit)
        return cross_distances(Y_new[None, :], Y_others, m, self.blocks_, self.criterion_weights)[0]

    def _choose(self, pairs, active_members, D_obj):
        tb = self.tie_break
        if len(pairs) == 1:
            return 0
        if callable(tb):
            return int(tb(pairs))
        if tb == "first":
            return 0
        if tb == "last":
            return len(pairs) - 1
        if tb == "random":
            return int(self.rng_.integers(len(pairs)))
        if tb == "lexicographic":
            keys = [tuple(sorted((min(active_members[u]), min(active_members[v])))) for u, v in pairs]
            return int(min(range(len(pairs)), key=lambda i: keys[i]))
        if tb == "compactness":
            # Функционал (8): f(C) = Σ_{i<p∈C} d(A_i,A_p) / N_C — минимизируется
            f = []
            for u, v in pairs:
                mem = list(active_members[u]) + list(active_members[v])
                sub = D_obj[np.ix_(mem, mem)]
                f.append(np.triu(sub, 1).sum() / len(mem))
            f = np.asarray(f)
            cand = np.flatnonzero(f <= f.min() + _TOL * max(1.0, abs(f.min())))
            return int(cand[0])
        raise ValueError(f"неизвестное правило разрешения равенств: {tb}")

    # ------------------------------------------------------------------
    def fit(self, K, blocks=None):
        K = check_counts(K)
        n, h = K.shape
        self.blocks_ = check_blocks(blocks if blocks is not None else self.blocks, h)
        self.rng_ = check_random_state(self.random_state)
        w = element_weights(self.blocks_, self.criterion_weights)
        N = 2 * n - 1
        Y = np.zeros((N, h))
        Y[:n] = K
        members = {i: (i,) for i in range(n)}
        active = list(range(n))  # порядок создания кластеров

        obj_metric = "d11" if self.metric == "d21" else self.metric
        D_obj = pairwise_distances(K, obj_metric, self.blocks_, self.criterion_weights)
        D_comp = (pairwise_distances(K, self.compactness_metric, self.blocks_, self.criterion_weights)
                  if self.compactness_metric is not None else D_obj)
        F = np.full((N, N), np.inf)   # расстояния между всеми когда-либо существовавшими кластерами
        F[:n, :n] = D_obj
        sizes = np.zeros(N)
        sizes[:n] = 1

        self.steps_ = []
        linkage_rows = []
        next_id = n
        while len(active) > 1:
            idx = np.asarray(active)
            sub = F[np.ix_(idx, idx)]
            iu = np.triu_indices(len(idx), 1)
            vals = sub[iu]
            dmin = vals.min()
            tie_mask = vals <= dmin + _TOL * max(1.0, abs(dmin))
            pairs = [(int(idx[a]), int(idx[b])) for a, b in zip(iu[0][tie_mask], iu[1][tie_mask])]
            k = self._choose(pairs, members, D_comp)
            u, v = pairs[k]
            height = dmin
            if self.metric == "d21" and self.linkage == "aggregate":
                # d21 = D / m(Z), Z — максимальное мультимножество текущего семейства кластеров
                height = dmin / float(np.dot(w, Y[idx].max(axis=0)))
            r = next_id
            next_id += 1
            members[r] = members[u] + members[v]
            sizes[r] = sizes[u] + sizes[v]
            if self.linkage == "aggregate":
                Y[r] = aggregate(np.vstack([Y[u], Y[v]]), self.aggregation)
            else:
                Y[r] = Y[u] + Y[v]
            self.steps_.append(MergeStep(len(self.steps_) + 1, u, v, float(height), r,
                                         tuple(sorted(members[r])), len(pairs), pairs))
            linkage_rows.append([u, v, float(height), sizes[r]])
            active.remove(u)
            active.remove(v)
            if active:
                others = np.asarray(active)
                if self.linkage == "aggregate":
                    drow = self._dist_rows(Y[r], Y[others])
                elif self.linkage == "single":
                    drow = np.minimum(F[u, others], F[v, others])
                elif self.linkage == "complete":
                    drow = np.maximum(F[u, others], F[v, others])
                elif self.linkage == "average":
                    nu, nv = sizes[u], sizes[v]
                    drow = (nu * F[u, others] + nv * F[v, others]) / (nu + nv)
                else:
                    raise ValueError(f"неизвестная связь {self.linkage}")
                F[r, others] = drow
                F[others, r] = drow
            active.append(r)
        self.linkage_matrix_ = np.asarray(linkage_rows, dtype=float)
        self.n_objects_ = n
        self.Y_ = Y
        target = int(self.n_clusters or 1)
        self.labels_ = self.labels_at(target)
        return self

    @staticmethod
    def _labels_from(active, members, n):
        lab = np.empty(n, dtype=int)
        for t, c in enumerate(sorted(active, key=lambda c: min(members[c]))):
            lab[list(members[c])] = t
        return lab

    def fit_predict(self, K, blocks=None):
        return self.fit(K, blocks).labels_

    # ------------------------------------------------------------------
    def merge_table(self):
        """Таблица последовательности объединений (для отчёта)."""
        import pandas as pd

        n = self.n_objects_
        rows = []
        for st in self.steps_:
            rows.append({
                "шаг": st.step,
                "кластер_1": _name(st.left, n),
                "кластер_2": _name(st.right, n),
                "расстояние": st.distance,
                "новый_кластер": _name(st.new_id, n),
                "состав": " ".join(f"A{i+1}" for i in st.members),
                "число_равных_пар": st.n_tied,
                "равные_пары": "; ".join(f"{_name(a, n)}-{_name(b, n)}" for a, b in st.tied_pairs),
            })
        return pd.DataFrame(rows)

    def labels_at(self, n_clusters):
        """Разбиение на заданное число кластеров по записанной последовательности слияний."""
        n = self.n_objects_
        members = {i: (i,) for i in range(n)}
        active = list(range(n))
        for st in self.steps_:
            if len(active) <= n_clusters:
                break
            members[st.new_id] = members[st.left] + members[st.right]
            active.remove(st.left)
            active.remove(st.right)
            active.append(st.new_id)
        return self._labels_from(active, members, n)


def petrovsky_hierarchical(K, metric="d11", aggregation="sum", tie_break="first", blocks=None,
                           criterion_weights=None):
    """Оригинальная иерархическая кластеризация Петровского (полное дерево)."""
    return MultisetAgglomerative(metric=metric, linkage="aggregate", aggregation=aggregation,
                                 tie_break=tie_break, blocks=blocks,
                                 criterion_weights=criterion_weights).fit(K)


def enumerate_tie_branches(K, n_clusters=2, metric="d11", linkage="aggregate", aggregation="sum",
                           blocks=None, criterion_weights=None, max_branches=5000):
    """Перебрать все ветвления алгоритма при равных расстояниях (шаг 3).

    Возвращает словарь: {frozenset разбиения: число ветвей}, а также общее число
    просмотренных ветвей. Разбиение — frozenset кортежей индексов объектов.
    """
    K = check_counts(K)
    results = {}
    count = [0]

    def run(prefix):
        choices = list(prefix)
        pos = [0]
        branch_points = []

        def chooser(pairs):
            i = pos[0]
            pos[0] += 1
            if i < len(choices):
                branch_points.append(len(pairs))
                return choices[i]
            branch_points.append(len(pairs))
            return 0

        model = MultisetAgglomerative(metric=metric, linkage=linkage, aggregation=aggregation,
                                      tie_break=chooser, blocks=blocks,
                                      criterion_weights=criterion_weights).fit(K)
        return model, branch_points

    stack = [[]]
    while stack and count[0] < max_branches:
        prefix = stack.pop()
        model, bp = run(prefix)
        count[0] += 1
        lab = model.labels_at(n_clusters)
        part = frozenset(tuple(np.flatnonzero(lab == t)) for t in np.unique(lab))
        results[part] = results.get(part, 0) + 1
        # добавить альтернативы для позиций после префикса
        for depth in range(len(prefix), len(bp)):
            for alt in range(1, bp[depth]):
                stack.append(list(prefix) + [0] * (depth - len(prefix)) + [alt])
    return results, count[0], (len(stack) > 0)


# ------------------------------------------------------------------------------
# Неиерархическая кластеризация (Петровский, 2009, ч.1: шаги 1–3, (9), (10))
# ------------------------------------------------------------------------------
class MultisetPartitioning:
    """Неиерархическая кластеризация с фиксированным числом кластеров g.

    center : 'aggregate' — объект относится к кластеру с ближайшим мультимножеством
             Y_t = Σ_{i∈C_t} A_i (первый вариант шага 2 у Петровского);
             'medoid' — центр A_t° = argmin_p Σ_{i∈C_t} d(A_i, A_p) (формула (9)),
             объект относится к ближайшему центру (второй вариант шага 2);
             'profile' — модификация: центр — нормированный суммарный профиль
             кластера, применяется с нормированными метриками.
    init : 'random' | 'kpp' (k-medoids++ по матрице расстояний) | массив меток.
    Качество разбиения — функционал (10): Σ_t Σ_{i∈C_t} d(A_i, центр_t).
    """

    def __init__(self, n_clusters=2, metric="d11", center="medoid", init="random", n_init=10,
                 max_iter=100, blocks=None, criterion_weights=None, random_state=None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.center = center
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.blocks = blocks
        self.criterion_weights = criterion_weights
        self.random_state = random_state

    def _init_labels(self, rng, D):
        n, g = D.shape[0], self.n_clusters
        if isinstance(self.init, (np.ndarray, list)):
            return np.asarray(self.init, dtype=int).copy()
        if self.init == "kpp":
            centers = [int(rng.integers(n))]
            for _ in range(1, g):
                dmin = D[:, centers].min(axis=1)
                p = dmin ** 2
                p = p / p.sum() if p.sum() > 0 else np.full(n, 1 / n)
                centers.append(int(rng.choice(n, p=p)))
            return np.argmin(D[:, centers], axis=1)
        lab = rng.permutation(np.arange(n) % g)
        return lab

    def _distances_to_centers(self, K, labels, D):
        g = self.n_clusters
        n = K.shape[0]
        out = np.full((n, g), np.inf)
        centers = []
        for t in range(g):
            idx = np.flatnonzero(labels == t)
            if idx.size == 0:
                centers.append(None)
                continue
            if self.center == "medoid":
                p = idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=0))]
                centers.append(int(p))
                out[:, t] = D[:, p]
            else:  # aggregate / profile — сумма мультимножеств кластера
                Y = K[idx].sum(axis=0)
                centers.append(Y)
                out[:, t] = cross_distances(K, Y[None, :], self.metric, self.blocks_,
                                            self.criterion_weights)[:, 0]
        return out, centers

    def fit(self, K, blocks=None):
        K = check_counts(K)
        n = K.shape[0]
        self.blocks_ = check_blocks(blocks if blocks is not None else self.blocks, K.shape[1])
        rng = check_random_state(self.random_state)
        D = pairwise_distances(K, self.metric, self.blocks_, self.criterion_weights)
        best = None
        n_init = 1 if isinstance(self.init, (np.ndarray, list)) else self.n_init
        for _ in range(n_init):
            lab = self._init_labels(rng, D)
            for it in range(self.max_iter):
                dist, centers = self._distances_to_centers(K, lab, D)
                new = np.argmin(dist, axis=1)
                # не допускать пустых кластеров: самый далёкий объект переносится в пустой
                for t in range(self.n_clusters):
                    if not np.any(new == t):
                        far = int(np.argmax(dist[np.arange(n), new]))
                        new[far] = t
                if np.array_equal(new, lab):
                    break
                lab = new
            dist, centers = self._distances_to_centers(K, lab, D)
            J = float(dist[np.arange(n), lab].sum())
            if best is None or J < best[0] - 1e-12:
                best = (J, lab.copy(), it + 1, centers)
        self.inertia_, self.labels_, self.n_iter_, self.centers_ = best
        return self

    def fit_predict(self, K, blocks=None):
        return self.fit(K, blocks).labels_
