"""Мультимножества и операции над ними (по А.Б. Петровскому, 2004; 2009, ч.1, разд.1).

Мультимножество A над конечным доменом X={x_1..x_h} задаётся вектором кратностей
k_A(x_j) >= 0. Все операции выполняются покомпонентно над векторами кратностей.

Помимо класса Multiset модуль содержит функции построения матриц «Объекты-Признаки»
из тензора экспертных оценок:
  * pooled_counts   — форма (1): общий счёт оценок по единой шкале X (Табл. 2 / L);
  * hyperscale_counts — форма (3): гипершкала X = X_1 ∪ ... ∪ X_m (Табл. 5 / K).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .validation import check_blocks, check_counts, check_ratings, check_weights


@dataclass
class Multiset:
    """Мультимножество с вектором кратностей ``counts`` над доменом ``labels``."""

    counts: np.ndarray
    labels: Sequence[str] | None = None
    name: str | None = None

    def __post_init__(self):
        self.counts = check_counts(self.counts, name=self.name or "multiset").ravel()
        if self.labels is None:
            self.labels = [f"x{j+1}" for j in range(self.counts.size)]
        if len(self.labels) != self.counts.size:
            raise ValueError("число меток не совпадает с размером домена")

    # --- базовые характеристики -------------------------------------------------
    @property
    def cardinality(self) -> float:
        """Мощность |A| = Σ k_A(x) — общее число экземпляров."""
        return float(self.counts.sum())

    @property
    def dimension(self) -> int:
        """Размерность /A/ = Σ χ_A(x) = |Supp A| — число различных элементов."""
        return int(np.count_nonzero(self.counts))

    @property
    def height(self) -> float:
        """Высота hgt A = max k_A(x)."""
        return float(self.counts.max()) if self.counts.size else 0.0

    @property
    def peak(self) -> str:
        """Пик мультимножества — элемент с максимальной кратностью (первый при равенстве)."""
        return self.labels[int(np.argmax(self.counts))]

    def support(self) -> list[str]:
        return [l for l, c in zip(self.labels, self.counts) if c > 0]

    def measure(self, weights=None) -> float:
        """Мера m(A) = Σ_j w_j k_A(x_j), w_j > 0 (при w=1 совпадает с мощностью)."""
        w = check_weights(weights, self.counts.size)
        return float(np.dot(w, self.counts))

    # --- отношения --------------------------------------------------------------
    def _check(self, other: "Multiset"):
        if self.counts.size != other.counts.size:
            raise ValueError("мультимножества заданы над разными доменами")

    def __eq__(self, other):
        return isinstance(other, Multiset) and np.array_equal(self.counts, other.counts)

    def issubset(self, other: "Multiset") -> bool:
        """B ⊆ A, если k_B(x) <= k_A(x) для всех x."""
        self._check(other)
        return bool(np.all(self.counts <= other.counts))

    # --- операции ---------------------------------------------------------------
    def _new(self, counts, name=None):
        return Multiset(np.asarray(counts, dtype=float), list(self.labels), name)

    def union(self, other):
        """Объединение: k_{A∪B} = max(k_A, k_B)."""
        self._check(other)
        return self._new(np.maximum(self.counts, other.counts))

    def intersection(self, other):
        """Пересечение: k_{A∩B} = min(k_A, k_B)."""
        self._check(other)
        return self._new(np.minimum(self.counts, other.counts))

    def __add__(self, other):
        """Арифметическое сложение: k_{A+B} = k_A + k_B."""
        self._check(other)
        return self._new(self.counts + other.counts)

    def __sub__(self, other):
        """Арифметическое вычитание: k_{A−B} = k_A − k_{A∩B}."""
        self._check(other)
        return self._new(self.counts - np.minimum(self.counts, other.counts))

    def symmetric_difference(self, other):
        """Симметрическая разность: k_{AΔB} = |k_A − k_B|."""
        self._check(other)
        return self._new(np.abs(self.counts - other.counts))

    def complement(self, Z: "Multiset"):
        """Дополнение до максимального мультимножества Z: k = k_Z − k_A (требует A ⊆ Z)."""
        self._check(Z)
        if not self.issubset(Z):
            raise ValueError("дополнение определено только для A ⊆ Z")
        return self._new(Z.counts - self.counts)

    def scale(self, b: float):
        """Умножение на число (репродукция): k_{bA} = b·k_A."""
        if b < 0:
            raise ValueError("коэффициент репродукции должен быть неотрицательным")
        return self._new(b * self.counts)

    def __mul__(self, other):
        """Арифметическое умножение: k_{A·B} = k_A·k_B (или умножение на число)."""
        if np.isscalar(other):
            return self.scale(float(other))
        self._check(other)
        return self._new(self.counts * other.counts)

    def power(self, n: int):
        """Арифметическая n-я степень: k_{A^n} = (k_A)^n."""
        return self._new(self.counts ** int(n))

    def direct_product(self, other):
        """Прямое произведение: k_{A×B}(x_i, y_j) = k_A(x_i)·k_B(y_j)."""
        counts = np.outer(self.counts, other.counts).ravel()
        labels = [f"({a},{b})" for a in self.labels for b in other.labels]
        return Multiset(counts, labels)

    def __repr__(self):
        body = ", ".join(f"{c:g}∘{l}" for c, l in zip(self.counts, self.labels))
        return f"{self.name or 'Multiset'}{{{body}}}"


# --- агрегирование групп мультимножеств -----------------------------------------
def aggregate(counts: np.ndarray, how: str = "sum", coef: Iterable[float] | None = None) -> np.ndarray:
    """Агрегировать строки матрицы кратностей в одно мультимножество класса.

    how: 'sum' (Y=ΣA_i), 'union' (Y=∪A_i, max), 'intersection' (Y=∩A_i, min).
    coef: необязательная линейная комбинация b_i·A_i (2009, ч.1, разд.2).
    """
    C = np.asarray(counts, dtype=float)
    if C.ndim == 1:
        C = C[None, :]
    if coef is not None:
        C = C * np.asarray(list(coef), dtype=float)[:, None]
    if how == "sum":
        return C.sum(axis=0)
    if how == "union":
        return C.max(axis=0)
    if how == "intersection":
        return C.min(axis=0)
    raise ValueError(f"неизвестный способ агрегирования: {how}")


# --- построение матриц «Объекты-Признаки» ---------------------------------------
def blocks_from_sizes(sizes: Sequence[int]):
    return check_blocks([int(s) for s in sizes], int(np.sum(sizes)))


def hyperscale_counts(R, n_grades) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Матрица K (форма (3)): k_{A_i}(x_{s,e}) — число экспертов, поставивших
    объекту i оценку e по критерию s. Пропуски (NaN) не учитываются.

    R: тензор (n объектов, k экспертов/версий, m критериев) с индексами градаций.
    Возвращает (K, blocks).
    """
    R, hs = check_ratings(R, n_grades)
    n, _, m = R.shape
    blocks = blocks_from_sizes(hs)
    K = np.zeros((n, sum(hs)))
    for s, (a, b) in enumerate(blocks):
        v = R[:, :, s]
        for e in range(hs[s]):
            K[:, a + e] = np.sum(v == e, axis=1)
    return K, blocks


def pooled_counts(R, n_grades: int) -> np.ndarray:
    """Матрица L (форма (1)): общий счёт оценок по единой шкале для всех критериев."""
    R, hs = check_ratings(R, n_grades)
    if len(set(hs)) != 1:
        raise ValueError("форма (1) требует одинаковой шкалы у всех критериев")
    h = hs[0]
    return np.stack([np.sum(R == e, axis=(1, 2)) for e in range(h)], axis=1).astype(float)


def version_counts(R, n_grades: int) -> np.ndarray:
    """Таблица L# — по строке на каждую версию (эксперта) объекта (форма (1))."""
    R, hs = check_ratings(R, n_grades)
    h = hs[0]
    n, k, _ = R.shape
    out = np.zeros((n * k, h))
    for i in range(n):
        for f in range(k):
            for e in range(h):
                out[i * k + f, e] = np.sum(R[i, f, :] == e)
    return out


def counts_to_profiles(K, blocks):
    """Нормированные профили: частоты градаций внутри каждого критерия.

    p_{i,s,e} = k_i(x_{s,e}) / Σ_e k_i(x_{s,e}). Если по критерию нет ни одной
    оценки, профиль по этому критерию заполняется NaN (используется для
    обработки пропусков в модифицированных метриках).
    """
    K = check_counts(K)
    blocks = check_blocks(blocks, K.shape[1])
    P = np.full_like(K, np.nan, dtype=float)
    for a, b in blocks:
        tot = K[:, a:b].sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            P[:, a:b] = np.where(tot > 0, K[:, a:b] / np.where(tot > 0, tot, 1), np.nan)
    return P


def cumulative_profiles(K, blocks, normalize=True):
    """Накопленные частоты F_{i,s}(e) = Σ_{e'<=e} p_{i,s,e'} для e=0..h_s-2.

    Последняя градация опускается (F=1 всегда). Градации упорядочены от худшей к
    лучшей. Возвращает (F, cblocks) — матрицу и блоки длины h_s-1.
    При normalize=False используются накопленные абсолютные кратности.
    """
    K = check_counts(K)
    blocks = check_blocks(blocks, K.shape[1])
    src = counts_to_profiles(K, blocks) if normalize else K
    cols, cblocks, pos = [], [], 0
    for a, b in blocks:
        c = np.cumsum(src[:, a:b], axis=1)[:, :-1]
        cols.append(c)
        cblocks.append((pos, pos + c.shape[1]))
        pos += c.shape[1]
    return np.concatenate(cols, axis=1), cblocks
