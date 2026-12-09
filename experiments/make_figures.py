"""Этап 10. Построение графиков и сравнительных таблиц по фактическим результатам
экспериментов (results/tables/*.csv). Запуск: python experiments/make_figures.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster as oc  # noqa: E402
from ordinalcluster import visualization as viz  # noqa: E402
from ordinalcluster.datasets import load_petrovsky_table2  # noqa: E402

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt = viz.plt

FACTOR_RU = {"n_objects": "число объектов", "n_experts": "число экспертов", "n_criteria": "число критериев",
             "n_grades": "число градаций шкалы", "noise": "уровень шума (σ, градаций)",
             "missing_rate": "доля пропусков", "contradiction": "доля противоречивых версий",
             "min_group_size": "мин. размер экспертной группы (из 9)"}

CL_SHOW = ["П: d11 + сумма", "П: d31 + сумма", "П: k-медоиды d11", "М: TV + average", "М: W1 + average",
           "М: k-медоиды W1", "Б: средние + Ward"]
CL_COLORS = viz.method_colors(CL_SHOW)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  ", name)


# 1. Данные автора: тепловые карты и дендрограмма -------------------------------------
K = load_petrovsky_table2().to_numpy(float)
lab = [f"A{i}" for i in range(1, 11)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
viz.plot_distance_heatmap(oc.pairwise_distances(K, "d11"), lab, "Табл. 2: d11", ax=axes[0])
viz.plot_distance_heatmap(oc.pairwise_distances(K, "wasserstein", [5]), lab, "Табл. 2: W1",
                          ax=axes[1], fmt="{:.2f}")
fig.tight_layout()
save(fig, "fig_author_heatmaps.png")

from ordinalcluster.datasets import EXPECTED_HIERARCHY_2009  # noqa: E402


class AuthorPath(oc.MultisetAgglomerative):
    """Повторяет выбор автора среди равных пар (с.11–12 ч.1)."""
    def _choose(self, pairs, members, D):
        k = len(self.names_) - 10 if hasattr(self, "names_") else 0
        if not hasattr(self, "names_"):
            self.names_ = {i: f"A{i+1}" for i in range(10)}
        step = len(self.names_) - 10
        if step < len(EXPECTED_HIERARCHY_2009):
            want = set(EXPECTED_HIERARCHY_2009[step][1])
            for j, (u, v) in enumerate(pairs):
                if {self.names_[u], self.names_[v]} == want:
                    self.names_[10 + step] = EXPECTED_HIERARCHY_2009[step][0]
                    return j
        self.names_[10 + step] = f"C{11 + step}"
        return 0


ma = AuthorPath("d11", "aggregate", "sum").fit(K)
mf = oc.petrovsky_hierarchical(K, tie_break="first")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
viz.plot_dendrogram(ma, lab, ax=axes[0], title="Путь автора (Табл. 2, d11 + сумма)")
viz.plot_merge_steps(ma, ax=axes[1], title="Шаги пути автора и число равных пар", names=ma.names_)
fig.tight_layout()
save(fig, "fig_author_dendrogram_steps.png")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
viz.plot_dendrogram(mf, lab, ax=axes[0], title="Другая ветвь (правило 'first')")
viz.plot_merge_steps(mf, ax=axes[1], title="Шаги ветви 'first'")
fig.tight_layout()
save(fig, "fig_author_alt_branch.png")

# 2. Кластеризация: ARI по факторам ----------------------------------------------------
cl = pd.read_csv(TAB / "exp_clustering.csv")
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, f in zip(axes.ravel(), FACTOR_RU):
    sub = cl[(cl.factor == f) & cl.method.isin(CL_SHOW)]
    viz.plot_metric_curves(sub, "level", "ARI", ax=ax, colors=CL_COLORS, xlabel=FACTOR_RU[f], ylabel="ARI")
    if f == "min_group_size":
        ax.invert_xaxis()
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Кластеризация: ARI относительно эталонных кластеров (среднее ± ст.откл., 20 повторов)")
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
save(fig, "fig_clustering_ari_factors.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
sub = cl[(cl.factor == "noise") & cl.method.isin(CL_SHOW)]
viz.plot_metric_curves(sub, "level", "NMI", ax=axes[0], colors=CL_COLORS, xlabel=FACTOR_RU["noise"], ylabel="NMI",
                       title="Устойчивость к шуму: NMI")
viz.plot_metric_curves(sub, "level", "silhouette_W1", ax=axes[1], colors=CL_COLORS, xlabel=FACTOR_RU["noise"],
                       ylabel="силуэт (общая метрика W1)", title="Силуэт в единой метрике W1")
axes[0].legend(fontsize=7)
fig.tight_layout()
save(fig, "fig_clustering_noise_nmi_silhouette.png")

# 3. Абляция метрика × связь -----------------------------------------------------------
ab = pd.read_csv(TAB / "exp_ablation.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, nz in zip(axes, sorted(ab.noise.unique())):
    p = ab[ab.noise == nz].pivot_table(index="metric", columns="linkage", values="ARI")
    p = p.loc[["d11", "d31", "tv", "wasserstein"], ["aggregate", "single", "complete", "average"]]
    p.index = ["d11", "d31", "TV", "W1"]
    p.columns = ["сумма (П)", "single", "complete", "average"]
    viz.plot_distance_heatmap(p.to_numpy(), list(p.columns), f"ARI, шум σ={nz}", ax=ax, fmt="{:.2f}")
    ax.set_yticks(range(4), p.index)
    ax.set_xticks(range(4), p.columns, rotation=30)
fig.tight_layout()
save(fig, "fig_ablation_metric_linkage.png")

# 4. Устойчивость ----------------------------------------------------------------------
stb = pd.read_csv(TAB / "exp_stability.csv")
g = stb.groupby("method")["ARI_to_original"].agg(["mean", "std"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 3.8))
cols = [viz.PALETTE[0] if n.startswith("М") else (viz.PALETTE[1] if n.startswith("П") else viz.PALETTE[2])
        for n in g.index]
ax.barh(range(len(g)), g["mean"], xerr=g["std"], color=cols, height=0.6, error_kw={"ecolor": viz.INK2, "lw": 1})
ax.set_yticks(range(len(g)), g.index)
ax.set_xlabel("ARI между разбиением исходных данных и бутстрэп-выборки экспертов")
ax.set_title("Устойчивость кластеризации (20 наборов × 10 бутстрэп-выборок)")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=viz.PALETTE[1], label="оригинальные (П)"),
                   Patch(color=viz.PALETTE[0], label="модификации (М)"),
                   Patch(color=viz.PALETTE[2], label="базовый (Б)")], loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "fig_stability.png")

# 5. Время и память ---------------------------------------------------------------------
sc = pd.read_csv(TAB / "exp_scaling.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
viz.plot_metric_curves(sc, "n_objects", "time_s", ax=axes[0], ylabel="время, с", xlabel="число объектов",
                       logy=True, title="Время выполнения")
viz.plot_metric_curves(sc, "n_objects", "peak_memory_mb", ax=axes[1], ylabel="пиковая память, МБ",
                       xlabel="число объектов", logy=True, title="Пиковое потребление памяти (tracemalloc)")
for ax in axes:
    ax.set_xscale("log")
axes[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
save(fig, "fig_scaling.png")

# 6. Сортировка ---------------------------------------------------------------------------
so = pd.read_csv(TAB / "exp_sorting.csv")
SO = list(dict.fromkeys(so.method))
so_col = viz.method_colors(SO)
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, f in zip(axes.ravel(), ["noise", "contradiction", "missing_rate", "n_experts", "min_group_size", "n_objects"]):
    viz.plot_metric_curves(so[so.factor == f], "level", "accuracy", ax=ax, colors=so_col, xlabel=FACTOR_RU[f],
                           ylabel="точность (тест)")
    if f == "min_group_size":
        ax.invert_xaxis()
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
fig.suptitle("Сортировка на 3 упорядоченных класса: точность на тестовой выборке (30%), 20 повторов")
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
save(fig, "fig_sorting_accuracy.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
viz.plot_metric_curves(so[so.factor == "noise"], "level", "MAE", ax=axes[0], colors=so_col,
                       xlabel=FACTOR_RU["noise"], ylabel="MAE по порядковым классам", title="Средняя абсолютная ошибка")
sub = so[(so.factor == "noise") & so.method.str.contains("МАСКА-каскад")]
viz.plot_metric_curves(sub, "level", "coverage", ax=axes[1], colors=so_col, xlabel=FACTOR_RU["noise"],
                       ylabel="доля объектов, классифицированных правилами (16)/(17)",
                       title="Покрытие оригинальных правил МАСКА")
axes[0].legend(fontsize=6.5)
fig.tight_layout()
save(fig, "fig_sorting_mae_coverage.png")

cm = pd.read_csv(TAB / "exp_sorting_confusion_noise1.csv")
show = ["П: МАСКА-каскад (d11, все разбиения)", "М: порядковая МАСКА", "М: профиль W1"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, mth in zip(axes, show):
    mat = cm[cm.method == mth].pivot(index="true", columns="pred", values="count").to_numpy()
    viz.plot_confusion(mat, ["1", "2", "3"], ax=ax, title=mth.replace(" (d11, все разбиения)", "\n(d11, все разбиения)"))
fig.suptitle("Матрицы ошибок сортировки (шум σ=1.0, сумма по 20 повторам)")
fig.tight_layout()
save(fig, "fig_sorting_confusion.png")

# 7. Ранжирование -----------------------------------------------------------------------
rk = pd.read_csv(TAB / "exp_ranking.csv")
RK = list(dict.fromkeys(rk.method))
rk_col = viz.method_colors(RK)
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, f in zip(axes.ravel(), ["noise", "missing_rate", "contradiction", "n_grades", "min_group_size", "n_experts"]):
    sub = rk[rk.factor == f]
    viz.plot_metric_curves(sub, "level", "kendall_tau", ax=ax, colors=rk_col, xlabel=FACTOR_RU[f],
                           ylabel="τ Кендалла со скрытой оценкой")
    if f == "min_group_size":
        ax.invert_xaxis()
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
fig.suptitle("Ранжирование: согласованность с истинным скрытым качеством (20 повторов). "
             "«М: W1 до идеала» совпадает со средним баллом")
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
save(fig, "fig_ranking_tau.png")

# 8. Сравнительные таблицы ----------------------------------------------------------------
def at_default(df, factor, level, metric):
    return df[(df.factor == factor) & (np.isclose(df.level, level))].groupby("method")[metric].agg(["mean", "std"])


rows = []
t = at_default(cl, "noise", 1.0, "ARI").join(at_default(cl, "noise", 1.0, "NMI"), rsuffix="_NMI")
t.columns = ["ARI", "ARI_std", "NMI", "NMI_std"]
t = t.join(stb.groupby("method")["ARI_to_original"].mean().rename("устойчивость"))
t = t.join(cl[cl.factor == "noise"].groupby("method")["time_s"].mean().rename("время_с"))
t.sort_values("ARI", ascending=False).round(3).to_csv(TAB / "table_clustering_comparison.csv")
s = at_default(so, "noise", 1.0, "accuracy").join(at_default(so, "noise", 1.0, "MAE"), rsuffix="_MAE")
s.columns = ["точность", "точность_std", "MAE", "MAE_std"]
s = s.join(so[(so.factor == "noise") & np.isclose(so.level, 1.0)].groupby("method")["coverage"].mean().rename("покрытие"))
s.sort_values("точность", ascending=False).round(3).to_csv(TAB / "table_sorting_comparison.csv")
r = rk[(rk.factor == "noise") & np.isclose(rk.level, 1.0)].groupby("method")[["kendall_tau", "spearman_rho"]].mean()
r = r.join(rk.groupby("method")["tie_fraction"].mean().rename("доля_равных_пар"))
r.sort_values("kendall_tau", ascending=False).round(4).to_csv(TAB / "table_ranking_comparison.csv")
print("таблицы сравнения сохранены")
