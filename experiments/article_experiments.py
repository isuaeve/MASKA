"""Эксперименты, результаты которых приведены в статье (Самойленко, Пархоменко, 2026).

Запуск:  python experiments/article_experiments.py [--seeds 20]
Выход:   results/article/clustering_runs.csv, clustering_table.csv,
         results/article/maska_runs.csv, maska_table.csv, summary.md

Все условия совпадают с разделом «Вычислительные эксперименты» статьи:
60 объектов, 5 экспертов, 6 критериев по 5 градаций, 3 эталонные группы, доля
противоречивых версий 0,1; один фактор меняется при неизменных остальных;
random_state = 0..seeds−1; средняя межгрупповая связь, равные расстояния разрешаются
по наименьшим номерам объектов.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster as oc  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

OUT = ROOT / "results" / "article"
OUT.mkdir(parents=True, exist_ok=True)
BASE = dict(n_objects=60, n_experts=5, n_criteria=6, n_grades=5, n_clusters=3, noise=0.8,
            contradiction=0.1, missing_rate=0.0)
CONDITIONS = {                      # название условия -> изменённые параметры генератора
    "σ = 0,6": dict(noise=0.6),
    "σ = 1": dict(noise=1.0),
    "1–9 экспертов": dict(n_experts=9, expert_group_size=(1, 9)),
    "5–9 экспертов": dict(n_experts=9, expert_group_size=(5, 9)),
    "30 % пропусков": dict(missing_rate=0.3),
}
MEASURES = {                        # обозначение в статье -> (метрика, параметр λ)
    "d11": ("d11", None),
    "Жаккар / d31": ("jaccard", None),
    "Отиаи": ("ochiai", None),
    "d_ord": ("ordinal_d11", None),
    "W1": ("wasserstein", None),
    "d_λ, λ = 0,10": ("dlambda", 0.10),
    "d_λ, λ = 0": ("dlambda", 0.0),
}


def cluster_job(args):
    cond, seed = args
    d = oc.make_group_ordinal(random_state=seed, **{**BASE, **CONDITIONS[cond]})
    K, bl = d.counts()
    rows = []
    for name, (metric, lam) in MEASURES.items():
        D = oc.pairwise_distances(K, metric, bl, lam=0.1 if lam is None else lam)
        lab = oc.MultisetAgglomerative("d11", "average", tie_break="lexicographic", n_clusters=3)
        lab = _fit_precomputed(lab, D)
        rows.append(dict(condition=cond, seed=seed, measure=name, linkage="средняя",
                         ARI=adjusted_rand_score(d.truth["cluster"], lab)))
    # исходная схема Петровского: d11 между суммами мультимножеств кластеров; из равных пар
    # берётся первая по порядку образования кластеров (как в примере автора)
    lab = oc.MultisetAgglomerative("d11", "aggregate", "sum", tie_break="first",
                                   n_clusters=3).fit_predict(K, bl)
    rows.append(dict(condition=cond, seed=seed, measure="d11", linkage="сложение (исходная)",
                     ARI=adjusted_rand_score(d.truth["cluster"], lab)))
    return rows


def _fit_precomputed(model, D):
    """Средняя связь по готовой матрице расстояний (чтобы использовать любую меру)."""
    from ordinalcluster.clustering import MultisetAgglomerative
    import ordinalcluster.clustering as cl
    orig = cl.pairwise_distances
    cl.pairwise_distances = lambda *a, **k: D
    try:
        return model.fit(np.zeros((D.shape[0], 1))).labels_
    finally:
        cl.pairwise_distances = orig


def maska_job(seed):
    d = oc.make_group_ordinal(random_state=seed, **{**BASE, "n_objects": 150, "noise": 1.0})
    K, bl = d.counts()
    V = d.vote_counts()
    y = d.majority_class("median")
    yt = d.truth["ordinal_class"]
    idx = np.arange(d.n_objects)
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=y)
    rows = []
    variants = {
        "исходный каскад: все разбиения, d11": oc.CascadeMASKA(3, objective="d11", partitions="all"),
        "каскад: пороги, d11": oc.CascadeMASKA(3, objective="d11", partitions="threshold"),
        "каскад: пороги, Жаккар (d31)": oc.CascadeMASKA(3, objective="jaccard", partitions="threshold"),
        "каскад: пороги, Отиаи": oc.CascadeMASKA(3, objective="ochiai", partitions="threshold"),
        "порядковая модель: пороги, согласованность": oc.OrdinalMASKA(3),
    }
    for name, m in variants.items():
        m.fit(K[tr], bl, V[tr], y[tr])
        if isinstance(m, oc.CascadeMASKA):
            p, unres = m.predict(K[te], return_unresolved=True)
        else:
            p, unres = m.predict(K[te]), np.zeros(len(te), bool)
        rows.append(dict(seed=seed, variant=name, n_test=len(te), correct=int(np.sum(p == yt[te])),
                         covered=int(np.sum(~unres)), correct_covered=int(np.sum((p == yt[te]) & ~unres))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    seeds = range(a.seeds)
    with ProcessPoolExecutor() as ex:
        cl = pd.DataFrame([r for rr in ex.map(cluster_job, [(c, s) for c in CONDITIONS for s in seeds]) for r in rr])
        ms = pd.DataFrame([r for rr in ex.map(maska_job, seeds) for r in rr])
    cl.to_csv(OUT / "clustering_runs.csv", index=False)
    ms.to_csv(OUT / "maska_runs.csv", index=False)
    tab = cl.pivot_table(index=["linkage", "measure"], columns="condition", values="ARI", aggfunc="mean")
    tab = tab[list(CONDITIONS)].round(3)
    tab.to_csv(OUT / "clustering_table.csv")
    g = ms.groupby("variant", sort=False)[["n_test", "correct", "covered", "correct_covered"]].sum()
    g["точность, %"] = (100 * g.correct / g.n_test).round(1)
    g["покрытие, %"] = (100 * g.covered / g.n_test).round(1)
    g["точность на покрытых, %"] = (100 * g.correct_covered / g.covered).round(1)
    g.to_csv(OUT / "maska_table.csv")
    md = ["# Результаты для статьи", f"Повторов: {a.seeds}; прогонов кластеризации: {len(cl)}; "
          f"прогонов сортировки: {len(ms)}.", "", "## Средний ARI", tab.to_markdown(), "",
          "## МАСКА (σ = 1, тест 30 %, суммы по повторам)", g.to_markdown()]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
