"""Групповая многокритериальная сортировка объектов.

Оригинальный метод МАСКА (Петровский, 2009, ч.2, разд.4; 2004, разд.4):
  шаг 1  — таблица решений K' (объекты × [значения критериев | сортирующие признаки]);
  шаг 2  — классы C_a, C_b по коллективному правилу «большинства голосов», мультимножества
           Y_a, Y_b (12), инвертированная таблица M^{-1}, категориальные R_l и
           содержательные Q_j мультимножества над Y'={y_a, y_b} (13);
  шаг 3  — для каждого критерия задача (15): разбиение значений шкалы на J_sa, J_sb с
           максимальным d(Q_sa, Q_sb); точность аппроксимации V_s = d(Q_sa*,Q_sb*)/d(R_a,R_b);
  шаг 4  — обобщённые правила (16), (17) для V_s >= V0;
  шаги 5–8 — жадный выбор комбинации критериев по разности N_a − N_ac (правила (18), (19));
  шаг 9  — класс C_c противоречиво классифицированных объектов (20).

Параметры, которые фиксируют неоднозначности статьи (см. отчёт, этап 6):
  objective='d11' | 'd21' | 'd31' — максимизируется расстояние по формуле (5) (как в
           примерах 1–2 статьи);
           'contrast' — |k_Qa(y_a) − k_Qa(y_b)| + |k_Qb(y_a) − k_Qb(y_b)|: именно эта
           величина воспроизводит все числа Табл. 10(iii) статьи;
           'agreement' — (k_Qa(y_a) − k_Qa(y_b)) + (k_Qb(y_b) − k_Qb(y_a)) = число
           «согласованных» минус число «несогласованных» оценок (модификация); совпадает
           с 'contrast', когда у разностей k_Ya(x_j) − k_Yb(x_j) есть оба знака, и имеет
           решение в замкнутом виде (каждое значение — в класс, где оно чаще);
  partitions='all' — все разбиения шкалы с непустыми частями (как в статье);
           'threshold' — только пороговые разбиения порядковой шкалы (модификация).
Модификации для упорядоченных классов: OrdinalMASKA (бинарная декомпозиция по порогам),
ProfileSorter (ближайший нормированный профиль класса); CascadeMASKA — каскад бинарных
разбиений, предложенный автором для числа классов > 2.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .distances import cross_distances
from .validation import check_blocks, check_counts, check_weights


# ------------------------------------------------------------------------------
# Целевые функции задачи (15) над двухэлементными мультимножествами {k(y_a), k(y_b)}
# ------------------------------------------------------------------------------
def _objective(qa, qb, kind, W=None):
    """qa, qb — пары (k(y_a), k(y_b)). Возвращает значение целевой функции."""
    Dv = abs(qa[0] - qb[0]) + abs(qa[1] - qb[1])
    if kind == "d11":
        return Dv
    if kind == "d21":
        return Dv / W if W else 0.0
    if kind == "d31":
        M = max(qa[0], qb[0]) + max(qa[1], qb[1])
        return Dv / M if M else 0.0
    if kind in ("jaccard",):
        M = max(qa[0], qb[0]) + max(qa[1], qb[1])
        return Dv / M if M else 0.0
    if kind == "ochiai":
        inter = min(qa[0], qb[0]) + min(qa[1], qb[1])
        den = np.sqrt((qa[0] + qa[1]) * (qb[0] + qb[1]))
        return 1.0 - inter / den if den else 0.0
    if kind == "agreement":
        return (qa[0] - qa[1]) + (qb[1] - qb[0])
    if kind == "contrast":  # величина, воспроизводящая числа Табл. 10(iii) статьи
        return abs(qa[0] - qa[1]) + abs(qb[0] - qb[1])
    raise ValueError(f"неизвестная целевая функция {kind}")


def _agreement(qa, qb):
    return (qa[0] - qa[1]) + (qb[1] - qb[0])


@dataclass
class CriterionSplit:
    criterion: int
    Ja: tuple
    Jb: tuple
    value: float
    V: float
    n_optimal: int
    Qa: tuple
    Qb: tuple


def best_split(Qa_col, Qb_col, kind="d11", partitions="all", W=None, oriented=True):
    # Шаг 4 табл. 1 статьи. partitions="all" — исходный перебор 2^h − 2 разбиений,
    # "threshold" — h − 1 пороговых разбиений (изменение); kind — мера d (d11, jaccard, ochiai, ...).
    """Решить задачу (15) для одного критерия.

    Qa_col, Qb_col — кратности k_Ya(x_j), k_Yb(x_j) значений шкалы критерия
    (градации упорядочены от худшей к лучшей).
    Возвращает (Ja, Jb, value, n_optimal, all_optimal).
    oriented=True — для симметричных целевых функций (d11, d21, d31, contrast) часть
    Q_sa должна быть «характерной» для C_a: agreement(Q_sa, Q_sb) >= 0.
    Равенство целевой функции разрешается по наибольшему 'agreement', затем по
    лексикографическому порядку Ja (детерминированно); n_optimal — число оптимальных
    разбиений (после отождествления разбиений, отличающихся только нулевыми значениями).
    """
    ya = np.asarray(Qa_col, float)
    yb = np.asarray(Qb_col, float)
    h = ya.size
    cand = []
    if partitions == "threshold":
        subsets = [tuple(range(t, h)) for t in range(1, h)]
    else:
        subsets = [S for r in range(1, h) for S in itertools.combinations(range(h), r)]
    seen = set()
    for Ja in subsets:
        Jb = tuple(j for j in range(h) if j not in Ja)
        qa = (ya[list(Ja)].sum(), yb[list(Ja)].sum())
        qb = (ya[list(Jb)].sum(), yb[list(Jb)].sum())
        if sum(qa) == 0 or sum(qb) == 0:
            continue  # пустое мультимножество не задаёт декомпозицию
        if oriented and kind != "agreement" and _agreement(qa, qb) < 0:
            continue  # ориентация: Q_sa — часть, характерная для класса C_a
        key = (qa, qb)
        val = _objective(qa, qb, kind, W)
        cand.append((val, _agreement(qa, qb), Ja, Jb, qa, qb, key in seen))
        seen.add(key)
    if not cand:
        return None
    best = max(c[0] for c in cand)
    opt = [c for c in cand if abs(c[0] - best) <= 1e-9 * max(1, abs(best))]
    n_opt = len({(c[4], c[5]) for c in opt})
    opt.sort(key=lambda c: (-c[1], len(c[2]), c[2]))
    v, _, Ja, Jb, qa, qb, _ = opt[0]
    return Ja, Jb, float(v), n_opt, opt


class MASKA:
    """Метод МАСКА для бинарной групповой сортировки (C_a — предпочтительный класс).

    Параметры
    ---------
    objective : 'd11' | 'd21' | 'd31' | 'agreement' | 'contrast' (см. описание модуля).
    partitions : 'all' | 'threshold'.
    majority : 'strict' — объект в C_a, если Σ_{l∈La} k(r_l) > Σ_{l∈Lb} k(r_l);
               'nonstrict' — при ">=" (так сделано в примере 2 статьи для A10).
    V0 : порог точности аппроксимации для включения критерия в правило (16).
    stop : 'improve' — добавлять критерии, пока N_a − N_ac строго растёт;
           'all' — построить полный жадный путь (все критерии с V_s >= V0).
    """

    def __init__(self, objective="d11", partitions="all", majority="strict", V0=0.0,
                 stop="improve", max_criteria=None):
        self.objective = objective
        self.partitions = partitions
        self.majority = majority
        self.V0 = V0
        self.stop = stop
        self.max_criteria = max_criteria

    # ------------------------------------------------------------------
    def collective_labels(self, vote_counts, La):
        V = np.asarray(vote_counts, float)
        g = V.shape[1]
        La = list(La)
        Lb = [l for l in range(g) if l not in La]
        va, vb = V[:, La].sum(1), V[:, Lb].sum(1)
        return (va >= vb) if self.majority == "nonstrict" else (va > vb)

    def fit(self, K, blocks, vote_counts, La=(0,), labels=None, criterion_names=None,
            value_names=None):
        """Обучить правило.

        K : матрица кратностей значений критериев (n × h), blocks — блоки критериев.
        vote_counts : кратности сортирующих признаков (n × g).
        La : индексы сортирующих признаков, относящих объект к классу C_a.
        labels : (необязательно) готовые метки коллективного класса (True — C_a).
        """
        # Шаг 1 (табл. 1 статьи): таблица решений K' = [K | V]
        K = check_counts(K)
        self.blocks_ = check_blocks(blocks, K.shape[1])
        V = check_counts(vote_counts, "vote_counts")
        g = V.shape[1]
        self.La_ = list(La)
        self.Lb_ = [l for l in range(g) if l not in self.La_]
        # Шаг 2: коллективный класс по большинству голосов и суммы мультимножеств классов Y_a, Y_b
        is_a = np.asarray(labels, bool) if labels is not None else self.collective_labels(V, self.La_)
        self.is_a_ = is_a
        self.Ya_ = np.concatenate([K[is_a].sum(0), V[is_a].sum(0)])
        self.Yb_ = np.concatenate([K[~is_a].sum(0), V[~is_a].sum(0)])
        # Шаги 3–5: мультимножества Q_j, R_a, R_b, задача (15) по каждому критерию, точность V_s
        self._fit_splits(K.shape[1])
        self.criterion_names_ = criterion_names or [f"Q{s+1}" for s in range(len(self.blocks_))]
        self.value_names_ = value_names
        # Шаги 6–7: жадный выбор критериев для правил C_a и C_b; класс противоречий C_c
        self._select(K, is_a)
        return self

    def _fit_splits(self, h):
        La, Lb = np.array(self.La_), np.array(self.Lb_)
        Ra = (self.Ya_[h + La].sum(), self.Yb_[h + La].sum())
        Rb = (self.Ya_[h + Lb].sum(), self.Yb_[h + Lb].sum())
        self.Ra_, self.Rb_ = Ra, Rb
        # W для d21: сумма максимальных кратностей по семейству B = {R_l, Q_j} над Y'
        fam = np.vstack([self.Ya_, self.Yb_]).T
        W = float(fam[:, 0].max() + fam[:, 1].max())
        self.W_ = W
        self.d_star_ = _objective(Ra, Rb, self.objective, W)
        self.d_star_d11_ = abs(Ra[0] - Rb[0]) + abs(Ra[1] - Rb[1])
        self.splits_ = []
        for s, (a, b) in enumerate(self.blocks_):
            res = best_split(self.Ya_[a:b], self.Yb_[a:b], self.objective, self.partitions, W)
            if res is None:
                continue
            Ja, Jb, val, n_opt, _ = res
            Vs = val / self.d_star_ if self.d_star_ else 0.0
            qa = (self.Ya_[a:b][list(Ja)].sum(), self.Yb_[a:b][list(Ja)].sum())
            qb = (self.Ya_[a:b][list(Jb)].sum(), self.Yb_[a:b][list(Jb)].sum())
            self.splits_.append(CriterionSplit(s, Ja, Jb, val, Vs, n_opt, qa, qb))
        self.splits_.sort(key=lambda sp: (-sp.value, sp.criterion))

    def fit_aggregated(self, Ya, Yb, blocks, La, Lb, criterion_names=None, value_names=None):
        """Шаги 2–4 по готовой агрегированной таблице решений M (2 × (h+g)), когда
        данные по отдельным объектам недоступны (как в Табл. 10 статьи)."""
        Ya, Yb = np.asarray(Ya, float), np.asarray(Yb, float)
        g = len(La) + len(Lb)
        h = Ya.size - g
        self.blocks_ = check_blocks(blocks, h)
        self.La_, self.Lb_ = list(La), list(Lb)
        self.Ya_, self.Yb_ = Ya, Yb
        self._fit_splits(h)
        self.criterion_names_ = criterion_names or [f"Q{s+1}" for s in range(len(self.blocks_))]
        self.value_names_ = value_names
        return self

    # ------------------------------------------------------------------
    def criterion_votes(self, K):
        """Матрица (n × m): +1 — критерий «голосует» за C_a (большинство оценок в Q_sa*),
        −1 — за C_b, 0 — поровну. Также возвращает разность голосов (нормированную)."""
        K = check_counts(K)
        m = len(self.blocks_)
        vote = np.zeros((K.shape[0], m))
        margin = np.zeros((K.shape[0], m))
        for sp in self.splits_:
            a, b = self.blocks_[sp.criterion]
            va = K[:, a:b][:, list(sp.Ja)].sum(1)
            vb = K[:, a:b][:, list(sp.Jb)].sum(1)
            vote[:, sp.criterion] = np.sign(va - vb)
            tot = va + vb
            margin[:, sp.criterion] = np.where(tot > 0, (va - vb) / np.where(tot > 0, tot, 1), 0)
        return vote, margin

    def _rule(self, vote, S, side):
        if not S:
            return np.ones(vote.shape[0], bool)
        return np.all(vote[:, S] == side, axis=1)

    def _greedy(self, vote, is_a, side):
        cand = [sp.criterion for sp in self.splits_ if sp.V >= self.V0]
        S, path = [], []
        best_score = None
        target = is_a if side == 1 else ~is_a
        while cand:
            scores = []
            for c in cand:
                fire = self._rule(vote, S + [c], side)
                N, Nc = int(np.sum(fire & target)), int(np.sum(fire & ~target))
                scores.append((N - Nc, N, -Nc, -cand.index(c), c))
            sc = max(scores)
            if self.stop == "improve" and best_score is not None and sc[0] <= best_score:
                break
            S.append(sc[4])
            cand.remove(sc[4])
            best_score = sc[0]
            path.append({"criteria": [self.criterion_names_[c] for c in S], "N": sc[1], "Nc": -sc[2],
                         "N_minus_Nc": sc[0]})
            if self.max_criteria and len(S) >= self.max_criteria:
                break
        return S, path

    def _select(self, K, is_a):
        vote, _ = self.criterion_votes(K)
        self.Sa_, self.path_a_ = self._greedy(vote, is_a, +1)
        self.Sb_, self.path_b_ = self._greedy(vote, is_a, -1)
        ra = self._rule(vote, self.Sa_, +1)
        rb = self._rule(vote, self.Sb_, -1)
        self.class_a_refined_ = np.flatnonzero(ra & is_a)       # (18): C_a \ C_ac
        self.class_b_refined_ = np.flatnonzero(rb & ~is_a)      # (19): C_b \ C_bc
        self.contradictory_ = np.flatnonzero((ra & ~is_a) | (rb & is_a))  # (20): C_c

    # ------------------------------------------------------------------
    def predict(self, K, fallback=False):
        """Классифицировать объекты по обобщённым правилам (16)/(17).

        Возвращает массив 'a' | 'b' | 'u' (не классифицирован: ни одно правило не
        выполнено или выполнены оба). При fallback=True неклассифицированные объекты
        относятся по знаку суммарного перевеса голосов по выбранным критериям
        (это дополнение реализации, у автора не описано).
        """
        vote, margin = self.criterion_votes(K)
        ra = self._rule(vote, self.Sa_, +1)
        rb = self._rule(vote, self.Sb_, -1)
        out = np.where(ra & ~rb, "a", np.where(rb & ~ra, "b", "u"))
        if fallback:
            S = sorted(set(self.Sa_) | set(self.Sb_))
            score = margin[:, S].sum(1) if S else np.zeros(len(out))
            out = np.where(out == "u", np.where(score > 0, "a", "b"), out)
        return out

    def decision_score(self, K):
        _, margin = self.criterion_votes(K)
        S = sorted(set(self.Sa_) | set(self.Sb_))
        return margin[:, S].sum(1) if S else np.zeros(K.shape[0])

    def summary(self):
        """Таблица классифицирующих признаков по критериям."""
        rows = []
        for sp in self.splits_:
            a, _ = self.blocks_[sp.criterion]
            nm = (self.value_names_ or [f"j{j}" for j in range(self.blocks_[-1][1])])
            rows.append({
                "критерий": self.criterion_names_[sp.criterion],
                "Q_sa*": " ".join(nm[a + j] for j in sp.Ja),
                "Q_sb*": " ".join(nm[a + j] for j in sp.Jb),
                "k_Qa(ya)": sp.Qa[0], "k_Qa(yb)": sp.Qa[1],
                "k_Qb(ya)": sp.Qb[0], "k_Qb(yb)": sp.Qb[1],
                "d(Qa*,Qb*)": sp.value, "V_s": sp.V, "число_оптимумов": sp.n_optimal,
            })
        return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# Каскад бинарных разбиений (предложение автора для g > 2 классов)
# ------------------------------------------------------------------------------
class CascadeMASKA:
    """Упорядоченные классы 0 < 1 < … < g−1 сортируются каскадом бинарных МАСКА:
    сначала «класс g−1» против остальных, затем среди остальных «g−2» против «ниже» и т.д.
    Обучение уровня l выполняется на объектах, коллективный класс которых <= l.
    Неклассифицированные на уровне объекты доопределяются по знаку перевеса голосов
    (fallback, отмечено в отчёте как дополнение реализации)."""

    def __init__(self, n_classes, **maska_kwargs):
        self.n_classes = n_classes
        self.kw = maska_kwargs

    def fit(self, K, blocks, vote_counts, y):
        K = check_counts(K)
        V = check_counts(vote_counts, "vote_counts")
        y = np.asarray(y)
        self.models_ = {}
        for l in range(self.n_classes - 1, 0, -1):
            idx = np.flatnonzero(y <= l)
            lab = y[idx] == l
            if lab.all() or (~lab).all():
                continue
            m = MASKA(**self.kw).fit(K[idx], blocks, V[idx][:, : l + 1], La=[l], labels=lab)
            self.models_[l] = m
        self.blocks_ = blocks
        return self

    def predict(self, K, return_unresolved=False):
        K = check_counts(K)
        n = K.shape[0]
        out = np.zeros(n, dtype=int)
        unresolved = np.zeros(n, bool)
        done = np.zeros(n, bool)
        for l in range(self.n_classes - 1, 0, -1):
            if l not in self.models_:
                continue
            m = self.models_[l]
            p = m.predict(K)
            u = p == "u"
            unresolved |= u & ~done
            pf = m.predict(K, fallback=True)
            hit = (pf == "a") & ~done
            out[hit] = l
            done |= hit
        return (out, unresolved) if return_unresolved else out


# ------------------------------------------------------------------------------
# Модификации для упорядоченных классов
# ------------------------------------------------------------------------------
class OrdinalMASKA:
    """Порядковая МАСКА: для каждого порога l=1..g−1 решается бинарная задача
    «класс >= l» против «класс < l» (декомпозиция Франка–Холла), разбиения шкал —
    пороговые, целевая функция — 'agreement' (по умолчанию). Прогноз — число порогов,
    которые объект «прошёл» по знаку перевеса голосов выбранных критериев; такой
    прогноз всегда лежит в 0..g−1 и монотонен по каждому критерию."""

    def __init__(self, n_classes, objective="agreement", partitions="threshold", **kw):
        self.n_classes = n_classes
        self.objective = objective
        self.partitions = partitions
        self.kw = kw

    def fit(self, K, blocks, vote_counts, y):
        K = check_counts(K)
        V = check_counts(vote_counts, "vote_counts")
        y = np.asarray(y)
        self.models_ = {}
        for l in range(1, self.n_classes):
            lab = y >= l
            if lab.all() or (~lab).all():
                continue
            self.models_[l] = MASKA(objective=self.objective, partitions=self.partitions,
                                    **self.kw).fit(K, blocks, V, La=list(range(l, self.n_classes)),
                                                   labels=lab)
        return self

    def predict(self, K):
        K = check_counts(K)
        out = np.zeros(K.shape[0], dtype=int)
        for l, m in self.models_.items():
            out += (m.predict(K, fallback=True) == "a").astype(int)
        return out


class ProfileSorter:
    """Сортировка по ближайшему профилю класса.

    Профиль класса l — сумма мультимножеств объектов обучающей выборки с коллективным
    классом l. С нормированными метриками ('wasserstein', 'tv') это частотный профиль,
    не зависящий от числа объектов и экспертов; с 'd11' — исходное расстояние до
    суммарного мультимножества (как в шаге 2 неиерархической кластеризации автора)."""

    def __init__(self, metric="wasserstein", criterion_weights=None):
        self.metric = metric
        self.criterion_weights = criterion_weights

    def fit(self, K, blocks, y):
        K = check_counts(K)
        self.blocks_ = check_blocks(blocks, K.shape[1])
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.profiles_ = np.vstack([K[y == c].sum(0) for c in self.classes_])
        return self

    def predict(self, K):
        D = cross_distances(check_counts(K), self.profiles_, self.metric, self.blocks_,
                            self.criterion_weights)
        return self.classes_[np.argmin(D, axis=1)]
