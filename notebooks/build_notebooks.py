"""Сборка и исполнение демонстрационных Jupyter Notebook без зависимости от jupyter.

Каждая ячейка выполняется в общем пространстве имён; текстовый вывод и рисунки
matplotlib сохраняются в .ipynb как фактические результаты. Запуск:
    python notebooks/build_notebooks.py
(при наличии Jupyter ноутбуки можно перезапустить обычным образом).
"""
import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

NOTEBOOKS = {
    "01_author_examples.ipynb": [
        ("md", "# 1. Оригинальные алгоритмы Петровского на данных статей\n"
               "Проверяем реализацию на таблицах из статей 2009 г. (ч.1 и ч.2)."),
        ("code", "import sys, os\nsys.path.insert(0, os.path.abspath('..'))\n"
                 "import numpy as np, pandas as pd\nimport ordinalcluster as oc\n"
                 "from ordinalcluster import datasets as ds, visualization as viz\n"
                 "L = ds.load_petrovsky_table2(); L"),
        ("md", "## Иерархическая кластеризация (ч.1, с.11–12): d11, сложение мультимножеств"),
        ("code", "K = L.to_numpy(float)\nm = oc.petrovsky_hierarchical(K, tie_break='first')\n"
                 "m.merge_table()[['шаг','кластер_1','кластер_2','расстояние','состав','равные_пары']]"),
        ("md", "Все ветвления алгоритма при равных расстояниях и итоговые разбиения на 2 кластера:"),
        ("code", "parts, n_branches, truncated = oc.enumerate_tie_branches(K, 2)\nprint('ветвей:', n_branches)\n"
                 "for p, c in parts.items():\n    print(c, [[f'A{i+1}' for i in cl] for cl in sorted(p, key=min)])"),
        ("code", "fig, ax = viz.plt.subplots(figsize=(6,3.5))\nviz.plot_dendrogram(m, list(L.index), ax=ax)\nviz.plt.show()"),
        ("md", "## МАСКА, пример 1 (ч.2, Табл. 6–7)"),
        ("code", "t6 = ds.load_petrovsky_table6()\nmk = oc.MASKA('d11').fit(t6.iloc[:, :5].to_numpy(float), [5],\n"
                 "    t6[['ra','rb']].to_numpy(float), La=[0], value_names=list(t6.columns[:5]))\n"
                 "print('d(Ra,Rb) =', mk.d_star_)\nmk.summary()"),
        ("md", "## МАСКА, Табл. 10 (конкурс ВТСП): целевая функция 'contrast' воспроизводит d и V_s"),
        ("code", "t10 = ds.load_petrovsky_table10(); sizes=[3,3,3,4,4,3]; idx=[]; pos=0\n"
                 "for h in sizes: idx += list(range(pos+h-1, pos-1, -1)); pos += h\n"
                 "Ya=t10.loc['Ya'].to_numpy(float); Yb=t10.loc['Yb'].to_numpy(float)\n"
                 "mk10 = oc.MASKA('contrast').fit_aggregated(np.r_[Ya[idx],Ya[-2:]], np.r_[Yb[idx],Yb[-2:]], sizes,\n"
                 "    [0],[1], value_names=[t10.columns[i] for i in idx])\n"
                 "print('d(Ra,Rb) =', mk10.d_star_)\nmk10.summary().round(3)"),
    ],
    "02_modifications_and_example.ipynb": [
        ("md", "# 2. Модификации и иллюстративный пример (5 проектов, 3 эксперта, 3 критерия)"),
        ("code", "import sys, os\nsys.path.insert(0, os.path.abspath('..')); sys.path.insert(0, os.path.abspath('../examples'))\n"
                 "import numpy as np, pandas as pd\nimport ordinalcluster as oc\nfrom ordinalcluster import visualization as viz\n"
                 "from illustrative_example import build, PROJ\nd = build(); K, bl = d.counts()\n"
                 "pd.DataFrame(K.astype(int), index=PROJ)"),
        ("md", "## Контрпример: d11 не учитывает порядок градаций"),
        ("code", "best, second, worst = [0,0,0,0,3.], [0,0,0,3,0.], [3,0,0,0,0.]\n"
                 "for m in ['d11','d31','wasserstein']:\n"
                 "    print(m, oc.distance(best, second, m, [5]), oc.distance(best, worst, m, [5]))"),
        ("md", "## Матрицы расстояний d11 и W1"),
        ("code", "fig, ax = viz.plt.subplots(1, 2, figsize=(9, 3.6))\n"
                 "viz.plot_distance_heatmap(oc.pairwise_distances(K,'d11',bl), PROJ, 'd11', ax=ax[0])\n"
                 "viz.plot_distance_heatmap(oc.pairwise_distances(K,'wasserstein',bl), PROJ, 'W1', ax=ax[1], fmt='{:.2f}')\n"
                 "viz.plt.tight_layout(); viz.plt.show()"),
        ("md", "## Кластеризация: оригинал против модификации"),
        ("code", "for metric, link in [('d11','aggregate'), ('wasserstein','average')]:\n"
                 "    m = oc.MultisetAgglomerative(metric, link, tie_break='lexicographic').fit(K, bl)\n"
                 "    print(metric, link, [PROJ[i] for i in np.flatnonzero(m.labels_at(2)==m.labels_at(2)[0])])"),
        ("md", "## Сортировка и ранжирование"),
        ("code", "for obj, part in [('d11','all'), ('agreement','threshold')]:\n"
                 "    mk = oc.MASKA(obj, part).fit(K, bl, d.vote_counts()[:, ::-1], La=[0])\n"
                 "    print(obj, part, dict(zip(PROJ, map(str, mk.predict(K)))))\n"
                 "print(oc.lexicographic_rank(K, bl))\nprint('W1-ранги:', oc.wasserstein_rank(K, bl)[1])"),
        ("md", "## Собственные данные пользователя: длинная таблица → GroupOrdinalData"),
        ("code", "df = d.to_long().head(8); print(df)\n"
                 "d2 = oc.GroupOrdinalData.from_long(d.to_long(), scales={c: [0,1,2] for c in d.criterion_names})\n"
                 "print(d2.counts()[0].shape)"),
    ],
    "03_experiments_overview.ipynb": [
        ("md", "# 3. Обзор результатов вычислительных экспериментов\n"
               "Таблицы получены скриптом `experiments/run_experiments.py --seeds 20`."),
        ("code", "import pandas as pd\nT = '../results/tables/'\n"
                 "pd.read_csv(T + 'table_clustering_comparison.csv')"),
        ("code", "pd.read_csv(T + 'table_sorting_comparison.csv')"),
        ("code", "pd.read_csv(T + 'table_ranking_comparison.csv')"),
        ("code", "a = pd.read_csv(T + 'exp_ablation.csv')\n"
                 "a.pivot_table(index=['noise','metric'], columns='linkage', values='ARI').round(2)"),
        ("md", "Генерация небольшого набора и одна кластеризация — пример воспроизводимого запуска:"),
        ("code", "import sys, os\nsys.path.insert(0, os.path.abspath('..'))\nimport ordinalcluster as oc\n"
                 "from sklearn.metrics import adjusted_rand_score\n"
                 "d = oc.make_group_ordinal(60, 5, 6, 5, 3, noise=0.8, contradiction=0.1, random_state=7)\n"
                 "K, bl = d.counts()\nfor metric, link in [('d11','aggregate'), ('wasserstein','average')]:\n"
                 "    lab = oc.MultisetAgglomerative(metric, link, tie_break='lexicographic', n_clusters=3).fit_predict(K, bl)\n"
                 "    print(metric, link, 'ARI =', round(adjusted_rand_score(d.truth['cluster'], lab), 3))"),
    ],
}


def run_notebook(cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *a, **k: None
    ns = {"__name__": "__main__"}
    nb_cells = []
    count = 0
    for kind, src in cells:
        if kind == "md":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
            continue
        count += 1
        outputs = []
        buf = io.StringIO()
        lines = src.rstrip().split("\n")
        with contextlib.redirect_stdout(buf):
            body, last = "\n".join(lines[:-1]), lines[-1]
            try:
                compile(last, "<cell>", "eval")
                is_expr = not last.startswith((" ", "\t"))
            except SyntaxError:
                is_expr = False
            if is_expr:
                exec(body, ns)
                val = eval(last, ns)
            else:
                exec(src, ns)
                val = None
        if buf.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue()})
        if val is not None:
            data = {"text/plain": repr(val)}
            if hasattr(val, "to_html"):
                data["text/html"] = val.to_html()
            outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {},
                            "data": data})
        for num in plt.get_fignums():
            fig = plt.figure(num)
            b = io.BytesIO()
            fig.savefig(b, format="png", bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": "<Figure>"}})
            plt.close(fig)
        nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "source": src,
                         "outputs": outputs})
    return {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                           "name": "python3"},
                                            "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    os.chdir(HERE)
    for name, cells in NOTEBOOKS.items():
        nb = run_notebook(cells)
        (HERE / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print("собран и исполнен:", name)
