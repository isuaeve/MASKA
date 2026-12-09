"""Визуализация результатов (matplotlib). Все функции возвращают объект Axes/Figure.

Цвета: категориальная палитра в фиксированном порядке (цвет следует за методом, а не
за его местом в рейтинге), тепловые карты — однотонная последовательная шкала.
"""
from __future__ import annotations

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list(
    "oc_blue", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def method_colors(methods):
    """Фиксированное сопоставление метод → цвет (в порядке первого появления)."""
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(methods)}


def plot_distance_heatmap(D, labels, title="Матрица расстояний", ax=None, annotate=True, fmt="{:g}"):
    D = np.asarray(D, float)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.45 * len(labels) + 2.2, 0.45 * len(labels) + 1.4))
    im = ax.imshow(D, cmap=SEQ)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ax.set_title(title)
    if annotate and len(labels) <= 16:
        thr = np.nanmax(D) * 0.55 if np.nanmax(D) > 0 else 1
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                v = D[i, j]
                ax.text(j, i, fmt.format(round(v, 2)), ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > thr else INK)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_dendrogram(model, labels=None, ax=None, title="Дендрограмма"):
    """Дендрограмма по последовательности слияний MultisetAgglomerative.

    У метода Петровского с суммированием высоты объединений могут убывать (инверсии);
    в этом случае дерево рисуется по порядку шагов, а фактические расстояния
    подписываются у узлов.
    """
    from scipy.cluster.hierarchy import dendrogram

    Z = model.linkage_matrix_.copy()
    heights = Z[:, 2].copy()
    monotone = np.all(np.diff(heights) >= -1e-12)
    if not monotone:
        Z[:, 2] = np.arange(1, len(Z) + 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.6))
    n = Z.shape[0] + 1
    labels = labels or [f"A{i+1}" for i in range(n)]
    dn = dendrogram(Z, labels=labels, ax=ax, color_threshold=0, above_threshold_color=PALETTE[0],
                    link_color_func=lambda k: PALETTE[0])
    for xs, ys in zip(dn["icoord"], dn["dcoord"]):
        x = 0.5 * (xs[1] + xs[2])
        y = ys[1]
        step = int(np.argmin(np.abs(Z[:, 2] - y)))
        ax.annotate(f"{heights[step]:g}", (x, y), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#ffffff", ec="none", alpha=0.9))
    ax.set_ylabel("расстояние" if monotone else "номер шага объединения")
    ax.set_title(title + ("" if monotone else " (есть инверсии высот)"))
    ax.grid(axis="x", visible=False)
    return ax


def plot_merge_steps(model, ax=None, title="Пошаговое выполнение", names=None):
    """Столбцы: расстояние на каждом шаге; подпись оси — объединяемая пара,
    число над столбцом — количество равных (одинаково близких) пар на шаге."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.2))
    st = model.steps_
    n = model.n_objects_
    names = names or {}
    nm = lambda c: names.get(c, f"A{c+1}" if c < n else f"C{c+1}")
    x = np.arange(1, len(st) + 1)
    ax.bar(x, [s.distance for s in st], color=[PALETTE[1] if s.n_tied > 1 else PALETTE[0] for s in st],
           width=0.6)
    for xi, s in zip(x, st):
        ax.annotate(f"{s.n_tied}", (xi, s.distance), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, [f"{i}: {nm(s.left)}+{nm(s.right)}" for i, s in zip(x, st)], rotation=45, ha="right",
                  fontsize=7)
    ax.set_ylabel("расстояние объединения")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE[0], label="единственная ближайшая пара"),
                       Patch(color=PALETTE[1], label="есть равные пары (число над столбцом)")],
              loc="upper left", fontsize=7)
    return ax


def plot_metric_curves(df, x, y, method_col="method", ax=None, title=None, colors=None,
                       ylabel=None, xlabel=None, logy=False):
    """Средние значения показателя по повторам (зерна) с интервалом ±1 ст. откл."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.2))
    methods = list(dict.fromkeys(df[method_col]))
    colors = colors or method_colors(methods)
    g = df.groupby([method_col, x])[y].agg(["mean", "std"]).reset_index()
    for m in methods:
        sub = g[g[method_col] == m].sort_values(x)
        ax.plot(sub[x], sub["mean"], marker="o", ms=4, color=colors[m], label=m)
        ax.fill_between(sub[x], sub["mean"] - sub["std"].fillna(0), sub["mean"] + sub["std"].fillna(0),
                        color=colors[m], alpha=0.12, linewidth=0)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if logy:
        ax.set_yscale("log")
    if title:
        ax.set_title(title)
    return ax


def plot_confusion(cm, labels, ax=None, title="Матрица ошибок"):
    cm = np.asarray(cm)
    if ax is None:
        _, ax = plt.subplots(figsize=(3.2, 2.9))
    im = ax.imshow(cm, cmap=SEQ)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("прогноз")
    ax.set_ylabel("истинный класс")
    ax.grid(False)
    thr = cm.max() * 0.55 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:g}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if cm[i, j] > thr else INK)
    ax.set_title(title)
    return ax


def plot_profiles(K, blocks, labels, criterion_names=None, grade_names=None, ax=None,
                  title="Частотные профили объектов"):
    """Сложенные горизонтальные полосы частот градаций по критериям для каждого объекта."""
    from .multisets import counts_to_profiles

    P = counts_to_profiles(K, blocks)
    m = len(blocks)
    hmax = max(b - a for a, b in blocks)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.35 * len(labels) * m + 1))
    shades = [SEQ(x) for x in np.linspace(0.2, 0.95, hmax)]
    yt, yl = [], []
    y = 0
    for i, lab in enumerate(labels):
        for s, (a, b) in enumerate(blocks):
            left = 0
            for e in range(b - a):
                v = 0 if np.isnan(P[i, a + e]) else P[i, a + e]
                ax.barh(y, v, left=left, color=shades[e], edgecolor="#ffffff", linewidth=1)
                left += v
            yt.append(y)
            yl.append(f"{lab} · {criterion_names[s] if criterion_names else s+1}")
            y += 1
        y += 0.6
    ax.set_yticks(yt, yl, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("доля оценок")
    ax.set_title(title)
    from matplotlib.patches import Patch
    names = grade_names or [f"градация {e+1}" for e in range(hmax)]
    ax.legend(handles=[Patch(color=shades[e], label=names[e]) for e in range(hmax)],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=hmax, fontsize=7)
    return ax
