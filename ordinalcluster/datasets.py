"""Загрузка и генерация данных групповых многокритериальных порядковых оценок.

Содержит:
  * GroupOrdinalData — контейнер тензора оценок R[объект, эксперт, критерий]
    (NaN — пропуск) и экспертных заключений о классе (сортирующий атрибут R);
  * загрузчики авторских таблиц Петровского (CSV в каталоге data/);
  * ожидаемые результаты автора для проверки реализации (EXPECTED_*);
  * генератор синтетических данных make_group_ordinal с параметром random_state.

Соглашение о порядке градаций: индекс 0 — худшая градация, h_s−1 — лучшая.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .multisets import hyperscale_counts, pooled_counts
from .validation import OrdinalClusterError, check_random_state, check_ratings

_PKG_DATA = Path(__file__).resolve().parent / "data"          # таблицы внутри установленного пакета
_REPO_DATA = Path(__file__).resolve().parent.parent / "data"  # каталог data/ репозитория
DATA_DIR = _PKG_DATA if (_PKG_DATA / "petrovsky2009_table2_L.csv").exists() else _REPO_DATA


# ------------------------------------------------------------------------------
# Контейнер данных
# ------------------------------------------------------------------------------
@dataclass
class GroupOrdinalData:
    """Групповые многокритериальные порядковые оценки.

    ratings : массив (n_objects, n_experts, n_criteria), значения — индексы
              градаций 0..h_s−1 (0 — худшая), NaN — оценка отсутствует.
    n_grades : число градаций каждого критерия.
    votes : необязательный массив (n_objects, n_experts) — номер класса,
            к которому эксперт отнёс объект (0 — наименее предпочтительный), NaN — нет.
    truth : словарь эталонных величин синтетических данных (кластер, класс, скрытая оценка).
    """

    ratings: np.ndarray
    n_grades: Sequence[int]
    votes: np.ndarray | None = None
    n_classes: int | None = None
    object_names: list | None = None
    criterion_names: list | None = None
    grade_labels: list | None = None
    truth: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        self.ratings, self.n_grades = check_ratings(self.ratings, self.n_grades)
        n, k, m = self.ratings.shape
        if self.object_names is None:
            self.object_names = [f"A{i+1}" for i in range(n)]
        if self.criterion_names is None:
            self.criterion_names = [f"Q{s+1}" for s in range(m)]
        if self.grade_labels is None:
            self.grade_labels = [[f"x{s+1}{e+1}" for e in range(h)] for s, h in enumerate(self.n_grades)]
        if self.votes is not None:
            self.votes = np.asarray(self.votes, dtype=float)
            if self.votes.shape != (n, k):
                raise OrdinalClusterError("votes: ожидается массив (n_objects, n_experts)")
            if self.n_classes is None:
                self.n_classes = int(np.nanmax(self.votes)) + 1

    # --- размеры ---
    @property
    def n_objects(self):
        return self.ratings.shape[0]

    @property
    def n_experts(self):
        return self.ratings.shape[1]

    @property
    def n_criteria(self):
        return self.ratings.shape[2]

    # --- мультимножественные представления ---
    def counts(self):
        """Матрица K (форма (3), гипершкала) и блоки критериев."""
        return hyperscale_counts(self.ratings, self.n_grades)

    def pooled(self):
        """Матрица L (форма (1)) — только при одинаковых шкалах."""
        return pooled_counts(self.ratings, self.n_grades[0])

    def vote_counts(self):
        """Кратности сортирующих признаков k(r_l): (n_objects, n_classes)."""
        if self.votes is None:
            raise OrdinalClusterError("в данных нет экспертных заключений о классах")
        return np.stack([np.sum(self.votes == l, axis=1) for l in range(self.n_classes)], axis=1).astype(float)

    def extended_counts(self):
        """Расширенная таблица решений K' = [K | k(r_1..r_g)] и блоки критериев."""
        K, blocks = self.counts()
        return np.hstack([K, self.vote_counts()]), blocks

    def majority_class(self, rule="median"):
        """Коллективный класс по заключениям экспертов.

        rule='plurality' — наибольшее число голосов (при равенстве — меньший класс);
        rule='median' — медиана порядковых заключений (нижняя медиана).
        """
        V = self.vote_counts()
        if rule == "plurality":
            return np.argmax(V, axis=1)
        cum = np.cumsum(V, axis=1)
        half = V.sum(axis=1, keepdims=True) / 2.0
        return np.argmax(cum >= half, axis=1)

    def subset(self, idx):
        idx = np.asarray(idx)
        truth = {k: (np.asarray(v)[idx] if np.ndim(v) and len(v) == self.n_objects else v)
                 for k, v in self.truth.items()}
        return GroupOrdinalData(self.ratings[idx], self.n_grades,
                                None if self.votes is None else self.votes[idx], self.n_classes,
                                [self.object_names[i] for i in idx], self.criterion_names,
                                self.grade_labels, truth, dict(self.params))

    # --- обмен с таблицами pandas ---
    def to_long(self):
        rows = []
        n, k, m = self.ratings.shape
        for i in range(n):
            for e in range(k):
                for s in range(m):
                    v = self.ratings[i, e, s]
                    if not np.isnan(v):
                        rows.append((self.object_names[i], f"E{e+1}", self.criterion_names[s], int(v)))
        return pd.DataFrame(rows, columns=["object", "expert", "criterion", "grade"])

    @classmethod
    def from_long(cls, df, object_col="object", expert_col="expert", criterion_col="criterion",
                  grade_col="grade", scales=None, vote_col=None, class_order=None):
        """Создать данные из «длинной» таблицы (по строке на оценку).

        scales : словарь {критерий: [градации от худшей к лучшей]}; если не задан,
                 градации должны быть целыми числами, упорядоченными по возрастанию качества.
        vote_col : столбец с заключением эксперта о классе (одинаков для всех строк пары
                   объект–эксперт); class_order — список классов от худшего к лучшему.
        """
        objs = list(dict.fromkeys(df[object_col]))
        exps = list(dict.fromkeys(df[expert_col]))
        crits = list(dict.fromkeys(df[criterion_col])) if scales is None else list(scales)
        R = np.full((len(objs), len(exps), len(crits)), np.nan)
        oi = {o: i for i, o in enumerate(objs)}
        ei = {e: i for i, e in enumerate(exps)}
        ci = {c: i for i, c in enumerate(crits)}
        if scales is None:
            vals = sorted(set(df[grade_col]))
            scales = {c: vals for c in crits}
        gi = {c: {g: j for j, g in enumerate(scales[c])} for c in crits}
        for row in df.itertuples(index=False):
            r = row._asdict()
            c = r[criterion_col]
            g = r[grade_col]
            if c not in ci or pd.isna(g):
                continue
            if g not in gi[c]:
                raise OrdinalClusterError(f"градация {g!r} отсутствует в шкале критерия {c!r}")
            R[oi[r[object_col]], ei[r[expert_col]], ci[c]] = gi[c][g]
        votes = None
        n_classes = None
        if vote_col is not None:
            votes = np.full((len(objs), len(exps)), np.nan)
            class_order = class_order or sorted(set(df[vote_col].dropna()))
            cl = {c: j for j, c in enumerate(class_order)}
            for row in df[[object_col, expert_col, vote_col]].dropna().itertuples(index=False):
                votes[oi[row[0]], ei[row[1]]] = cl[row[2]]
            n_classes = len(class_order)
        return cls(R, [len(scales[c]) for c in crits], votes, n_classes, objs, crits,
                   [list(map(str, scales[c])) for c in crits])


# ------------------------------------------------------------------------------
# Авторские данные (Петровский, 2009)
# ------------------------------------------------------------------------------
def _read(name):
    return pd.read_csv(DATA_DIR / name, index_col=0)


def load_petrovsky_table1():
    """Табл. 1: оценки 10 объектов по 8 признакам (шкала 1..5)."""
    return _read("petrovsky2009_table1_Q.csv")


def load_petrovsky_table2():
    """Табл. 2: мультимножества оценок L (форма (1)), x1='1' (худшая) … x5='5' (лучшая)."""
    return _read("petrovsky2009_table2_L.csv")


def load_petrovsky_table3():
    """Табл. 3: две версии каждого объекта (Q#)."""
    return pd.read_csv(DATA_DIR / "petrovsky2009_table3_Qsharp.csv")


def load_petrovsky_table4():
    return pd.read_csv(DATA_DIR / "petrovsky2009_table4_Lsharp.csv")


def load_petrovsky_table5():
    """Табл. 5: K — мультимножества над гипершкалой X1∪…∪X8 (форма (3))."""
    return _read("petrovsky2009_table5_K.csv")


def load_petrovsky_table6():
    return _read("petrovsky2009_table6_Lprime.csv")


def load_petrovsky_table7():
    return _read("petrovsky2009_table7_M.csv")


def load_petrovsky_table8():
    return _read("petrovsky2009_table8_Kprime.csv")


def load_petrovsky_table9():
    return _read("petrovsky2009_table9_M.csv")


def load_petrovsky_table10():
    """Табл. 10(ii): агрегированная таблица M конкурса ВТСП (градация x_s1 — лучшая)."""
    return _read("petrovsky2009_table10_M_htsc.csv")


def load_petrovsky_table10_reported():
    return pd.read_csv(DATA_DIR / "petrovsky2009_table10_iii_reported.csv")


def petrovsky_versions_as_data():
    """Табл. 3 как GroupOrdinalData: 10 объектов × 2 версии × 8 критериев, шкала 1..5."""
    t3 = load_petrovsky_table3()
    crit = [f"Q{s}" for s in range(1, 9)]
    objs = list(dict.fromkeys(t3["object"]))
    R = np.zeros((len(objs), 2, 8))
    for _, row in t3.iterrows():
        R[objs.index(row["object"]), int(row["version"]) - 1] = row[crit].to_numpy() - 1
    t8 = load_petrovsky_table8()
    votes = np.zeros((len(objs), 2))
    for i, o in enumerate(objs):
        ra, rb = int(t8.loc[o, "ra"]), int(t8.loc[o, "rb"])
        votes[i] = [1] * ra + [0] * rb  # 1 — класс Ca (лучший), 0 — класс Cb
    return GroupOrdinalData(R, [5] * 8, votes, 2, objs, crit)


# Ожидаемые результаты автора (2009, ч.1, с.11–12): иерархическая кластеризация по Табл. 2,
# метрика d11, кластеры образуются сложением мультимножеств.
EXPECTED_HIERARCHY_2009 = [
    # (новый кластер, состав, расстояние, мультимножество Y)
    ("C11", ("A1", "A6"), 0, (0, 0, 0, 8, 8)),
    ("C12", ("A4", "A8"), 2, (0, 2, 3, 6, 5)),
    ("C13", ("A7", "A9"), 4, (3, 5, 7, 1, 0)),
    ("C14", ("A2", "A3"), 8, (7, 4, 2, 3, 0)),
    ("C15", ("C11", "A5"), 8, (0, 0, 0, 15, 9)),
    ("C16", ("C12", "A10"), 8, (0, 2, 4, 8, 10)),
    ("C17", ("C13", "C14"), 12, (10, 9, 9, 4, 0)),
    ("C18", ("C15", "C16"), 14, (0, 2, 4, 23, 19)),
]
EXPECTED_FINAL_2CLUSTERS_2009 = [("A2", "A3", "A7", "A9"), ("A1", "A4", "A5", "A6", "A8", "A10")]

# МАСКА, пример 1 (2009, ч.2, с.8): Табл. 6–7.
EXPECTED_MASKA_EX1 = {
    "class_a": ("A1", "A4", "A5", "A6", "A8", "A10"),
    "class_b": ("A2", "A3", "A7", "A9"),
    "d_RaRb": 60,
    "Qa": ("x4", "x5"),
    "Qb": ("x1", "x2", "x3"),
    "d_QaQb": 60,
}
# МАСКА, пример 2 (2009, ч.2, с.9–10): Табл. 8–9; d — значения d11, приведённые автором.
EXPECTED_MASKA_EX2 = {
    "class_a": ("A1", "A4", "A5", "A6", "A8", "A10"),
    "class_b": ("A2", "A3", "A7", "A9"),
    "d_RaRb": 18,
    "per_criterion": {
        "Q1": (("x13", "x14", "x15"), ("x11", "x12"), 16),
        "Q2": (("x24", "x25"), ("x21", "x22", "x23"), 18),
        "Q3": (("x33", "x34", "x35"), ("x31", "x32"), 12),
        "Q4": (("x44", "x45"), ("x41", "x42", "x43"), 14),
        "Q5": (("x53", "x54", "x55"), ("x51", "x52"), 14),
        "Q6": (("x64", "x65"), ("x61", "x62", "x63"), 18),
        "Q7": (("x74", "x75"), ("x71", "x72", "x73"), 16),
        "Q8": (("x84", "x85"), ("x81", "x82", "x83"), 16),
    },
}


# ------------------------------------------------------------------------------
# Генератор синтетических данных
# ------------------------------------------------------------------------------
def make_group_ordinal(n_objects=60, n_experts=5, n_criteria=6, n_grades=5, n_clusters=3,
                       noise=0.6, contradiction=0.0, missing_rate=0.0, expert_group_size=None,
                       separation=1.0, expert_bias=0.3, n_classes=None, cluster_weights=None,
                       random_state=None):
    """Сгенерировать групповые многокритериальные порядковые оценки.

    Модель. Объекты принадлежат n_clusters эталонным кластерам. Кластер c имеет уровень
    качества level_c (кластеры упорядочены) и собственный «рисунок» по критериям.
    Скрытое качество объекта по критерию s: x_is ∈ [0,1]. Эксперт e воспринимает его как
    y_ies = x_is·(h_s−1) + b_e + ε, ε ~ N(0, noise) — шум в единицах градаций,
    b_e ~ N(0, expert_bias) — систематический сдвиг эксперта, и ставит градацию
    round(y) с обрезкой в [0, h_s−1].

    contradiction — вероятность того, что эксперт даёт объекту «противоречивую версию»:
        все его оценки объекта зеркально отражаются (h_s−1−градация), заключение тоже.
    missing_rate — доля случайно пропущенных отдельных оценок (NaN).
    expert_group_size — размер экспертной группы объекта: int или (min, max); объект
        оценивают случайно выбранные эксперты из пула n_experts.
    n_classes — число упорядоченных классов для сортировки (по умолчанию n_clusters);
        эксперт относит объект к классу, ближайшему к его воспринятому среднему качеству.
    random_state — зерно генератора для воспроизводимости.
    """
    rng = check_random_state(random_state)
    hs = np.broadcast_to(np.asarray(n_grades, dtype=int), (n_criteria,)).copy()
    K = int(n_clusters)
    G = int(n_classes or n_clusters)
    p = np.full(K, 1.0 / K) if cluster_weights is None else np.asarray(cluster_weights, float)
    p = p / p.sum()
    # почти сбалансированные размеры кластеров
    sizes = np.floor(p * n_objects).astype(int)
    sizes[: n_objects - sizes.sum()] += 1
    cluster = rng.permutation(np.repeat(np.arange(K), sizes))
    levels = 0.5 + separation * (np.linspace(0, 1, K) - 0.5) * 0.6 if K > 1 else np.array([0.5])
    pattern = rng.uniform(-0.15, 0.15, size=(K, n_criteria)) * separation
    mu = np.clip(levels[:, None] + pattern, 0.02, 0.98)
    x = np.clip(mu[cluster] + rng.normal(0, 0.05, size=(n_objects, n_criteria)), 0, 1)

    bias = rng.normal(0, expert_bias, size=n_experts)
    y = x[:, None, :] * (hs - 1)[None, None, :] + bias[None, :, None] \
        + rng.normal(0, noise, size=(n_objects, n_experts, n_criteria))
    R = np.clip(np.rint(y), 0, (hs - 1)[None, None, :]).astype(float)
    perceived = np.clip(y / (hs - 1)[None, None, :], 0, 1).mean(axis=2)  # (n, e)

    # заключения о классе: ближайший центр класса на шкале [0,1]
    class_centers = (np.arange(G) + 0.5) / G
    if G == K:
        class_centers = levels
    votes = np.argmin(np.abs(perceived[:, :, None] - class_centers[None, None, :]), axis=2).astype(float)

    contra = rng.random((n_objects, n_experts)) < contradiction
    R = np.where(contra[:, :, None], (hs - 1)[None, None, :] - R, R)
    votes = np.where(contra, (G - 1) - votes, votes)

    if expert_group_size is not None:
        lo, hi = (expert_group_size, expert_group_size) if np.isscalar(expert_group_size) else expert_group_size
        lo, hi = int(max(1, lo)), int(min(n_experts, hi))
        for i in range(n_objects):
            k_i = int(rng.integers(lo, hi + 1))
            off = rng.permutation(n_experts)[k_i:]
            R[i, off, :] = np.nan
            votes[i, off] = np.nan
    if missing_rate > 0:
        miss = rng.random(R.shape) < missing_rate
        R[miss] = np.nan
        # у каждого объекта остаётся хотя бы одна оценка
        for i in range(n_objects):
            if np.all(np.isnan(R[i])):
                e = int(rng.integers(n_experts))
                s = int(rng.integers(n_criteria))
                R[i, e, s] = np.clip(np.rint(y[i, e, s]), 0, hs[s] - 1)

    order = np.argsort(levels)
    rank = np.empty(K, dtype=int)
    rank[order] = np.arange(K)
    truth = {
        "cluster": cluster,
        "ordinal_class": rank[cluster] if G == K else np.argmin(
            np.abs(x.mean(axis=1)[:, None] - class_centers[None, :]), axis=1),
        "latent_score": x.mean(axis=1),
        "latent": x,
        "contradictory": contra,
    }
    params = dict(n_objects=n_objects, n_experts=n_experts, n_criteria=n_criteria,
                  n_grades=list(map(int, hs)), n_clusters=K, noise=noise, contradiction=contradiction,
                  missing_rate=missing_rate, expert_group_size=expert_group_size,
                  separation=separation, expert_bias=expert_bias, n_classes=G,
                  random_state=random_state if not isinstance(random_state, np.random.Generator) else None)
    return GroupOrdinalData(R, list(map(int, hs)), votes, G, truth=truth, params=params)


def resample_experts(data: GroupOrdinalData, random_state=None):
    """Бутстрэп экспертов: для каждого объекта версии (эксперты) выбираются с возвращением.

    Используется для оценки устойчивости алгоритмов к изменению исходных данных.
    """
    rng = check_random_state(random_state)
    n, k, m = data.ratings.shape
    idx = rng.integers(0, k, size=(n, k))
    R = np.take_along_axis(data.ratings, idx[:, :, None].repeat(m, axis=2), axis=1)
    V = None if data.votes is None else np.take_along_axis(data.votes, idx, axis=1)
    return GroupOrdinalData(R, data.n_grades, V, data.n_classes, data.object_names,
                            data.criterion_names, data.grade_labels, dict(data.truth), dict(data.params))
