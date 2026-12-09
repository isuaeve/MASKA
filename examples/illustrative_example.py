"""Этап 11. Иллюстративный пример: 5 научных проектов, 3 эксперта, 3 критерия,
шкала «низкий» < «средний» < «высокий».

Запуск: python examples/illustrative_example.py
Печатает все шаги и сохраняет таблицы в results/tables/example_*.csv,
рисунки — в results/figures/fig_example_*.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster as oc  # noqa: E402
from ordinalcluster import visualization as viz  # noqa: E402

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

G = {"Н": 0, "С": 1, "В": 2}  # низкий, средний, высокий
CRIT = ["К1 Новизна", "К2 Значимость", "К3 Реализуемость"]
PROJ = ["P1", "P2", "P3", "P4", "P5"]
# оценки: проект -> [эксперт E1, E2, E3] -> (К1, К2, К3)
RAW = {
    "P1": ["ВВС", "ВВВ", "ВСВ"],
    "P2": ["ВСС", "СВВ", "ВВС"],
    "P3": ["ССС", "ССН", "ССС"],
    "P4": ["ННН", "НСН", "СНН"],
    "P5": ["НВН", "ВНС", "НВН"],
}
# рекомендации экспертов: + поддержать (класс C_a), − отклонить (C_b)
VOTES = {"P1": "+++", "P2": "++−", "P3": "−+−", "P4": "−−−", "P5": "+−−"}


def build():
    R = np.array([[[G[c] for c in RAW[p][e]] for e in range(3)] for p in PROJ], float)
    votes = np.array([[1 if v == "+" else 0 for v in VOTES[p]] for p in PROJ], float)
    return oc.GroupOrdinalData(R, [3, 3, 3], votes, 2, PROJ, CRIT,
                               [["низкий", "средний", "высокий"]] * 3)


def main():
    data = build()
    out = []

    def say(s=""):
        out.append(s)
        print(s)

    # 1. Исходные оценки
    say("1. Исходные экспертные оценки (Н/С/В) и рекомендации")
    rows = [{"проект": p, "эксперт": f"E{e+1}", **{CRIT[s]: RAW[p][e][s] for s in range(3)},
             "рекомендация": VOTES[p][e]} for p in PROJ for e in range(3)]
    t1 = pd.DataFrame(rows)
    t1.to_csv(TAB / "example_1_ratings.csv", index=False)
    say(t1.to_markdown(index=False))

    # 2. Мультимножества (форма (3))
    K, bl = data.counts()
    cols = [f"{c.split()[0]}:{g}" for c in CRIT for g in ("Н", "С", "В")]
    t2 = pd.DataFrame(K.astype(int), index=PROJ, columns=cols)
    t2["r_a(+)"] = data.vote_counts()[:, 1].astype(int)
    t2["r_b(−)"] = data.vote_counts()[:, 0].astype(int)
    t2.to_csv(TAB / "example_2_multisets.csv")
    say("\n2. Мультимножества k(x) над гипершкалой X1∪X2∪X3 и сортирующими признаками")
    say(t2.to_markdown())

    # 3–5. Матрицы расстояний
    D11 = oc.pairwise_distances(K, "d11", bl)
    D31 = oc.pairwise_distances(K, "d31", bl)
    DW = oc.pairwise_distances(K, "wasserstein", bl)
    for name, D in [("d11", D11), ("d31", D31), ("W1", DW)]:
        pd.DataFrame(np.round(D, 4), index=PROJ, columns=PROJ).to_csv(TAB / f"example_3_distance_{name}.csv")
    say("\n3. Оригинальная метрика d11 (попарно)")
    say(pd.DataFrame(D11.astype(int), index=PROJ, columns=PROJ).to_markdown())
    say("\n4. Модифицированная метрика W1 (нормированная, по накопленным частотам)")
    say(pd.DataFrame(np.round(DW, 3), index=PROJ, columns=PROJ).to_markdown())
    # ручная проверка (приведена в отчёте)
    assert D11[0, 2] == 14 and D11[0, 3] == 16
    assert abs(DW[0, 2] - (0.5 + 1 / 3 + 0.5) / 3) < 1e-12

    fig, axes = viz.plt.subplots(1, 2, figsize=(8.6, 3.6))
    viz.plot_distance_heatmap(D11, PROJ, "d11 (оригинальная)", ax=axes[0])
    viz.plot_distance_heatmap(DW, PROJ, "W1 (модифицированная)", ax=axes[1], fmt="{:.2f}")
    fig.tight_layout()
    fig.savefig(FIG / "fig_example_distances.png")
    viz.plt.close(fig)

    # 6–7. Иерархическая кластеризация
    say("\n6. Последовательность объединения кластеров")
    m_orig = oc.MultisetAgglomerative("d11", "aggregate", "sum", tie_break="first").fit(K, bl)
    m_mod = oc.MultisetAgglomerative("wasserstein", "average", tie_break="lexicographic").fit(K, bl)
    for name, m in [("П: d11 + сумма", m_orig), ("М: W1 + average", m_mod)]:
        tab = m.merge_table()
        tab["состав"] = tab["состав"].str.replace("A", "P")
        for c in ("кластер_1", "кластер_2", "новый_кластер", "равные_пары"):
            tab[c] = tab[c].str.replace("A", "P")
        tab.to_csv(TAB / f"example_6_merges_{'orig' if m is m_orig else 'mod'}.csv", index=False)
        say(f"\n{name}")
        say(tab[["шаг", "кластер_1", "кластер_2", "расстояние", "состав", "число_равных_пар"]]
            .to_markdown(index=False))
    say("\n7. Итоговые кластеры (2 кластера)")
    for name, m in [("П: d11 + сумма", m_orig), ("М: W1 + average", m_mod)]:
        lab = m.labels_at(2)
        say(f"{name}: " + " | ".join("{" + ",".join(PROJ[i] for i in np.flatnonzero(lab == t)) + "}"
                                     for t in np.unique(lab)))
    fig, axes = viz.plt.subplots(1, 2, figsize=(9, 3.4))
    viz.plot_dendrogram(m_orig, PROJ, ax=axes[0], title="П: d11 + сумма")
    viz.plot_dendrogram(m_mod, PROJ, ax=axes[1], title="М: W1 + average")
    fig.tight_layout()
    fig.savefig(FIG / "fig_example_dendrograms.png")
    viz.plt.close(fig)

    # 8. Сортировка
    say("\n8. Сортировка МАСКА: C_a — «поддержать», C_b — «отклонить»")
    V = data.vote_counts()[:, ::-1]  # столбец 0 — r_a (+), 1 — r_b (−)
    names = [f"{c.split()[0]}:{g}" for c in CRIT for g in ("Н", "С", "В")]
    res = {}
    for label, kw in [("П: d11, все разбиения", dict(objective="d11", partitions="all")),
                      ("М: agreement, пороговые", dict(objective="agreement", partitions="threshold"))]:
        mk = oc.MASKA(**kw).fit(K, bl, V, La=[0], criterion_names=CRIT, value_names=names)
        res[label] = mk
        sm = mk.summary()
        sm.to_csv(TAB / f"example_8_maska_{'orig' if 'd11' in label else 'mod'}.csv", index=False)
        say(f"\n{label}: коллективный класс C_a = {[PROJ[i] for i in np.flatnonzero(mk.is_a_)]}, "
            f"d(R_a,R_b) = {mk.d_star_:g}")
        say(sm[["критерий", "Q_sa*", "Q_sb*", "d(Qa*,Qb*)", "V_s", "число_оптимумов"]].round(3)
            .to_markdown(index=False))
        say(f"Правило (16) для C_a: критерии {[CRIT[c] for c in mk.Sa_]}; правило (17) для C_b: "
            f"{[CRIT[c] for c in mk.Sb_]}; прогноз: {dict(zip(PROJ, map(str, mk.predict(K))))}; "
            f"противоречивые (20): {[PROJ[i] for i in mk.contradictory_]}")

    # 9. Ранжирование
    say("\n9. Ранжирование")
    lex = oc.lexicographic_rank(K, bl)
    dW, rW = oc.wasserstein_rank(K, bl)
    d1, r1 = oc.reference_distance_rank(K, bl, "d11", "ideal")
    t9 = pd.DataFrame({"проект": PROJ, "S1 (число «высоких»)": lex.S1.astype(int),
                       "S2 (число «средних»)": lex.S2.astype(int), "ранг П (S1,S2,S3)": lex["rank"],
                       "d1(A_max, P)": d1.astype(int), "W1 до идеала": np.round(dW, 3), "ранг М (W1)": rW})
    t9.to_csv(TAB / "example_9_ranking.csv", index=False)
    say(t9.to_markdown(index=False))

    # 10. Сравнение
    say("\n10. Сравнение: см. отчёт, раздел «Иллюстративный пример».")
    fig, ax = viz.plt.subplots(figsize=(7, 6))
    viz.plot_profiles(K, bl, PROJ, [c.split()[0] for c in CRIT], ["низкий", "средний", "высокий"], ax=ax,
                      title="Частотные профили проектов по критериям")
    fig.savefig(FIG / "fig_example_profiles.png")
    viz.plt.close(fig)
    (TAB / "example_log.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
