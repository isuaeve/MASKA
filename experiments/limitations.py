"""Этап 6. Численные контрпримеры и проверки ограничений оригинальных методов.

Запуск: python experiments/limitations.py
Результат: results/tables/limitations_*.csv и results/tables/limitations_summary.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster as oc  # noqa: E402
from ordinalcluster.datasets import load_petrovsky_table2, load_petrovsky_table9  # noqa: E402
from ordinalcluster.sorting import best_split  # noqa: E402

OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
lines = ["# Этап 6. Численные контрпримеры (получены запуском experiments/limitations.py)\n"]


def section(title):
    lines.append(f"\n## {title}\n")


def emit(text):
    lines.append(text)
    print(text)


# 1. Порядок градаций -------------------------------------------------------------
section("1. Метрики d11/d21/d31 не учитывают порядок градаций")
best, second, worst = np.array([0, 0, 0, 0, 3.]), np.array([0, 0, 0, 3, 0.]), np.array([3, 0, 0, 0, 0.])
rows = []
for m in ["d11", "d31", "wasserstein"]:
    rows.append({"метрика": m, "d(«все 5», «все 4»)": oc.distance(best, second, m, [5]),
                 "d(«все 5», «все 1»)": oc.distance(best, worst, m, [5])})
df1 = pd.DataFrame(rows)
df1.to_csv(OUT / "limitations_1_order.csv", index=False)
emit(df1.to_markdown(index=False))

# 2. Размер кластера --------------------------------------------------------------
section("2. Влияние размера кластера при агрегировании сложением")
A = np.array([0, 0, 0, 4, 4.])  # объект A1 из Табл. 2
B = np.array([0, 0, 0, 7, 1.])  # объект A5
rows = []
for r in range(1, 6):
    Y = r * A  # кластер из r одинаковых копий A
    rows.append({"копий A1 в кластере": r, "d11(Y, A1)": oc.distance(Y, A, "d11"),
                 "d11(Y, A5)": oc.distance(Y, B, "d11"), "d31(Y, A1)": round(oc.distance(Y, A, "d31"), 3),
                 "W1(Y, A1)": oc.distance(Y, A, "wasserstein", [5]),
                 "W1(Y, A5)": round(oc.distance(Y, B, "wasserstein", [5]), 3)})
df2 = pd.DataFrame(rows)
df2.to_csv(OUT / "limitations_2_cluster_size.csv", index=False)
emit(df2.to_markdown(index=False))
emit("\nКластер из r копий A1 удаляется от самого A1 линейно по d11 (8(r−1)); уже при r>=2 "
     "d11(Y,A1)=d11(Y,A5): метрика перестаёт отличать объект, совпадающий с кластером по профилю, "
     "от объекта с другим профилем. d31 также растёт с r; W1 по нормированным профилям — нет.")

# 3. Число экспертов -------------------------------------------------------------
section("3. Разное число экспертов у объектов")
P = np.array([0, 1, 2, 0.])
rows = [{"экспертов": n, "d11(P×n/3, P)": oc.distance(P * n / 3, P, "d11"),
         "d31": round(oc.distance(P * n / 3, P, "d31"), 3), "W1": oc.distance(P * n / 3, P, "wasserstein", [4])}
        for n in (3, 6, 9, 12)]
df3 = pd.DataFrame(rows)
df3.to_csv(OUT / "limitations_3_experts.csv", index=False)
emit(df3.to_markdown(index=False))
emit("\nОдинаковые доли оценок при разном числе экспертов дают ненулевое d11 и d31.")

# 4. d21 ≡ d11 по последовательности объединений ---------------------------------
section("4. Метрика d21 даёт ту же последовательность объединений, что и d11")
same = 0
N = 50
for seed in range(N):
    d = oc.make_group_ordinal(25, 5, 4, 5, 3, noise=0.8, random_state=seed)
    K, bl = d.counts()
    m1 = oc.MultisetAgglomerative("d11", "aggregate", tie_break="first").fit(K, bl)
    m2 = oc.MultisetAgglomerative("d21", "aggregate", tie_break="first").fit(K, bl)
    same += all((a.left, a.right) == (b.left, b.right) for a, b in zip(m1.steps_, m2.steps_))
emit(f"Совпадение последовательностей объединений: {same} из {N} наборов. "
     "Причина: на каждом шаге знаменатель m(Z) общий для всех пар, argmin не меняется.")

# 5. Равные расстояния -------------------------------------------------------------
section("5. Равенство расстояний и ветвление алгоритма (данные Табл. 2)")
K2 = load_petrovsky_table2().to_numpy(float)
parts, nb, trunc = oc.enumerate_tie_branches(K2, 2)
rows = []
for p, c in sorted(parts.items(), key=lambda kv: -kv[1]):
    rows.append({"разбиение на 2 кластера": " | ".join(
        "{" + ",".join(f"A{i+1}" for i in sorted(cl)) + "}" for cl in sorted(p, key=min)),
        "число ветвей": c})
df5 = pd.DataFrame(rows)
df5.to_csv(OUT / "limitations_5_ties_author.csv", index=False)
emit(f"Всего ветвей алгоритма: {nb}.\n")
emit(df5.to_markdown(index=False))
rows = []
for seed in range(30):
    d = oc.make_group_ordinal(12, 3, 3, 3, 3, noise=0.8, random_state=seed)
    K, bl = d.counts()
    for metric, link in [("d11", "aggregate"), ("wasserstein", "average")]:
        m = oc.MultisetAgglomerative(metric, link).fit(K, bl)
        ps, nbr, tr = oc.enumerate_tie_branches(K, 3, metric, link, blocks=bl, max_branches=3000)
        rows.append({"seed": seed, "метод": f"{metric}+{link}",
                     "доля шагов с равенствами": np.mean([s.n_tied > 1 for s in m.steps_]),
                     "ветвей": nbr, "усечено": tr, "различных разбиений на 3": len(ps)})
df5b = pd.DataFrame(rows)
df5b.to_csv(OUT / "limitations_5_ties_synthetic.csv", index=False)
emit("\nСинтетика (12 объектов, 3 эксперта, 3 критерия по 3 градации, 30 наборов):\n")
emit(df5b.groupby("метод")[["доля шагов с равенствами", "ветвей", "различных разбиений на 3"]]
     .agg(["mean", "max"]).round(3).to_markdown())

# 6. Пропуски ---------------------------------------------------------------------
section("6. Пропущенные оценки")
full = np.array([0, 0, 3., 0, 0, 3.])     # 3 эксперта, лучшие оценки по 2 критериям
part = np.array([0, 0, 1., 0, 0, 1.])     # 1 эксперт, те же лучшие оценки
low = np.array([0, 1, 2., 0, 1, 2.])      # 3 эксперта, оценки ниже
rows = []
for m in ["d11", "d31", "wasserstein"]:
    rows.append({"метрика": m, "d(полный, частичный)": round(oc.distance(full, part, m, [3, 3]), 3),
                 "d(полный, ниже)": round(oc.distance(full, low, m, [3, 3]), 3)})
df6 = pd.DataFrame(rows)
df6.to_csv(OUT / "limitations_6_missing.csv", index=False)
emit(df6.to_markdown(index=False))
emit("\nОбъект с теми же (лучшими) оценками, но от одного эксперта вместо трёх, по d11 так же "
     "далёк от полного объекта, как объект с худшими оценками, а по d31 — даже дальше; "
     "по W1 на нормированных профилях расстояние равно 0.")
d = oc.make_group_ordinal(40, 5, 4, 5, missing_rate=0.3, random_state=0)
K, bl = d.counts()
lex = oc.lexicographic_rank(K, bl)["rank"].to_numpy()
_, rd = oc.reference_distance_rank(K, bl, "d11", "ideal", n_raters=5)
emit(f"\nРанжирование при 30% пропусков: τ Кендалла между правилом S¹,S²,… и прямым d1 до идеала = "
     f"{oc.rank_agreement(lex, rd)['kendall_tau']:.3f} (при полных данных первые уровни совпадают).")

# 7. Связи между критериями --------------------------------------------------------
section("7. Потеря информации о взаимосвязях критериев и экспертов")
R1 = np.array([[[4, 0], [0, 4]]], float)   # эксперт 1: (5,1), эксперт 2: (1,5)
R2 = np.array([[[4, 4], [0, 0]]], float)   # эксперт 1: (5,5), эксперт 2: (1,1)
K1, _ = oc.hyperscale_counts(R1, 5)
K2b, _ = oc.hyperscale_counts(R2, 5)
emit(f"Объект 1: эксперты (5,1) и (1,5); объект 2: (5,5) и (1,1). Мультимножества совпадают: "
     f"{np.array_equal(K1, K2b)}; d11 = {oc.distance(K1[0], K2b[0], 'd11'):g}. "
     "Совместное распределение оценок (корреляция критериев внутри эксперта) теряется; "
     "в форме (1) теряется и принадлежность оценки критерию.")

# 8. Целевая функция задачи (15) МАСКА ---------------------------------------------
section("8. Целевая функция задачи (15) метода МАСКА")
t9 = load_petrovsky_table9()
Ya, Yb = t9.loc["Ya"].to_numpy(float), t9.loc["Yb"].to_numpy(float)
rows = []
for s in range(8):
    a, b = 5 * s, 5 * s + 5
    for kind, part in [("d11", "all"), ("d11", "threshold"), ("agreement", "threshold")]:
        Ja, Jb, v, nopt, _ = best_split(Ya[a:b], Yb[a:b], kind, part)
        rows.append({"критерий": f"Q{s+1}", "правило": f"{kind}/{part}",
                     "Q_sa*": ",".join(f"x{s+1}{j+1}" for j in Ja), "значение": v, "оптимумов": nopt})
df8 = pd.DataFrame(rows)
df8.to_csv(OUT / "limitations_8_maska_objective.csv", index=False)
emit(df8.pivot(index="критерий", columns="правило", values="Q_sa*").to_markdown())
emit("\nПри разбиениях общего вида максимум d11 для Q5 достигается на {x52,x53,x54} против "
     "{x51,x55}: в «класс C_a» попадает градация 2 и не попадает градация 5 — разбиение, не "
     "интерпретируемое как порядковое правило.")

# 9. Ранжирование: идеал против антиидеала, некомпенсаторность ---------------------------
section("9. Ранжирование по идеалу и антиидеалу")
Kr = np.array([[1, 0, 0, 0, 2.], [0, 0, 0, 3, 0.], [0, 1, 1, 1, 0.]])
lex = oc.lexicographic_rank(Kr, [5])
_, ra = oc.reference_distance_rank(Kr, [5], "d11", "anti")
_, rw = oc.wasserstein_rank(Kr, [5])
df9 = pd.DataFrame({"объект": ["A: {1,5,5}", "B: {4,4,4}", "C: {2,3,4}"],
                    "ранг по идеалу (S1,S2,…)": lex["rank"], "ранг по антиидеалу": ra, "ранг по W1": rw})
df9.to_csv(OUT / "limitations_9_ranking.csv", index=False)
emit(df9.to_markdown(index=False))
emit("\nЛексикографическое правило ставит объект A с одной худшей и двумя лучшими оценками выше "
     "объекта B с тремя «хорошими» (некомпенсаторность); по антиидеалу B и C равны и лучше A. "
     "Автор отмечает возможность несовпадения, но не даёт правила выбора.")

# 10. Сложность ----------------------------------------------------------------------
section("10. Вычислительная сложность (замер)")
rows, rows2 = [], []
for n in (50, 100, 200, 400):
    d = oc.make_group_ordinal(n, 5, 6, 5, 3, random_state=0)
    K, bl = d.counts()
    t = time.perf_counter()
    oc.MultisetAgglomerative("d11", "aggregate").fit(K, bl)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    oc.MultisetAgglomerative("wasserstein", "average").fit(K, bl)
    t2 = time.perf_counter() - t
    rows.append({"n": n, "П: d11+сумма, с": round(t1, 3), "М: W1+average, с": round(t2, 3)})
for h in (3, 5, 7, 9, 11, 13):
    t = time.perf_counter()
    best_split(np.arange(h) + 1.0, np.arange(h)[::-1] + 1.0, "d11", "all")
    rows2.append({"h_s": h, "разбиений (2^h−2)": 2 ** h - 2,
                 "МАСКА (15), все разбиения, с": round(time.perf_counter() - t, 4)})
df10 = pd.DataFrame(rows)
df10.to_csv(OUT / "limitations_10_complexity_clustering.csv", index=False)
emit(df10.to_markdown(index=False))
df10b = pd.DataFrame(rows2)
df10b.to_csv(OUT / "limitations_10_complexity_maska.csv", index=False)
emit("\n" + df10b.to_markdown(index=False))

(OUT / "limitations_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\nСохранено:", OUT / "limitations_summary.md")
