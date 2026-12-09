"""Этап 9. Сравнительные вычислительные эксперименты: оригинальные методы Петровского
против модификаций и простых базовых методов.

Запуск:  python experiments/run_experiments.py [--seeds 10] [--only clustering,sorting,...]
Результаты: results/tables/exp_*.csv (по строке на прогон) и exp_*_summary.csv.

Принципы:
  * один фактор варьируется при фиксированных остальных (значения по умолчанию — DEFAULT);
  * каждый вариант повторяется для random_state = 0..seeds−1;
  * для сортировки — разбиение на обучающую (70%) и тестовую (30%) выборки, стратифицированное
    по коллективному классу экспертов; качество — относительно истинного класса.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import tracemalloc
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster as oc  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,  # noqa: E402
                             normalized_mutual_info_score, silhouette_score)
from sklearn.model_selection import train_test_split  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

DEFAULT = dict(n_objects=60, n_experts=5, n_criteria=6, n_grades=5, n_clusters=3, noise=0.8,
               contradiction=0.1, missing_rate=0.0, expert_group_size=None)

FACTORS = {
    "n_objects": [30, 60, 120, 240],
    "n_experts": [3, 5, 9, 15],
    "n_criteria": [2, 4, 6, 10],
    "n_grades": [3, 5, 7, 9],
    "noise": [0.3, 0.6, 1.0, 1.5, 2.0],
    "missing_rate": [0.0, 0.1, 0.2, 0.3, 0.5],
    "contradiction": [0.0, 0.1, 0.2, 0.3, 0.4],
    "min_group_size": [9, 7, 5, 3, 1],  # пул 9 экспертов, размер группы объекта ~ U[min, 9]
}


def make_data(factor, level, seed, base=None):
    p = dict(base or DEFAULT)
    if factor == "min_group_size":
        p["n_experts"] = 9
        p["expert_group_size"] = (int(level), 9)
    elif factor is not None:
        p[factor] = level
    return oc.make_group_ordinal(random_state=seed, **p)


def mean_scores(data):
    """Базовый метод «усреднения»: средний нормированный балл по каждому критерию."""
    R = data.ratings / (np.asarray(data.n_grades) - 1)[None, None, :]
    with np.errstate(all="ignore"):
        M = np.nanmean(R, axis=1)
    col = np.nanmean(M, axis=0)
    return np.where(np.isnan(M), col[None, :], M)


# ------------------------------------------------------------------ методы кластеризации
def hier(metric, link, agg="sum", tb="first"):
    def f(K, bl, data, k, seed):
        return oc.MultisetAgglomerative(metric, link, agg, tie_break=tb, n_clusters=k).fit_predict(K, bl)
    return f


def part(metric, center):
    def f(K, bl, data, k, seed):
        return oc.MultisetPartitioning(k, metric, center=center, init="random", n_init=10,
                                       random_state=seed).fit_predict(K, bl)
    return f


def ward_mean(K, bl, data, k, seed):
    Z = linkage(mean_scores(data), "ward")
    return fcluster(Z, k, "maxclust") - 1


CLUSTER_METHODS = {
    "П: d11 + сумма": (hier("d11", "aggregate"), "d11"),
    "П: d31 + сумма": (hier("d31", "aggregate"), "d31"),
    "П: d11 + объединение": (hier("d11", "aggregate", "union"), "d11"),
    "П: d11 + пересечение": (hier("d11", "aggregate", "intersection"), "d11"),
    "М: TV + average": (hier("tv", "average", tb="lexicographic"), "tv"),
    "М: W1 + average": (hier("wasserstein", "average", tb="lexicographic"), "wasserstein"),
    "М: W1 + сумма (профиль)": (hier("wasserstein", "aggregate", tb="lexicographic"), "wasserstein"),
    "П: k-медоиды d11": (part("d11", "medoid"), "d11"),
    "П: агрегат d11": (part("d11", "aggregate"), "d11"),
    "М: k-медоиды W1": (part("wasserstein", "medoid"), "wasserstein"),
    "Б: средние + Ward": (ward_mean, None),
}


def run_clustering_job(args):
    factor, level, seed = args
    data = make_data(factor, level, seed)
    K, bl = data.counts()
    k = data.params["n_clusters"]
    truth = data.truth["cluster"]
    Dw = oc.pairwise_distances(K, "wasserstein", bl)
    own = {}
    rows = []
    for name, (fn, metric) in CLUSTER_METHODS.items():
        t = time.perf_counter()
        lab = fn(K, bl, data, k, seed)
        dt = time.perf_counter() - t
        if metric and metric not in own:
            own[metric] = oc.pairwise_distances(K, metric, bl)
        nl = len(np.unique(lab))
        rows.append({
            "factor": factor, "level": level, "seed": seed, "method": name,
            "ARI": adjusted_rand_score(truth, lab), "NMI": normalized_mutual_info_score(truth, lab),
            "silhouette_W1": silhouette_score(Dw, lab, metric="precomputed") if 1 < nl < len(lab) else np.nan,
            "silhouette_own": (silhouette_score(own[metric], lab, metric="precomputed")
                               if metric and 1 < nl < len(lab) else np.nan),
            "time_s": dt, "n_found_clusters": nl,
            "max_cluster_share": np.bincount(lab).max() / len(lab),
        })
    return rows


# ------------------------------------------------------------------ сортировка
def threshold_baseline(score_tr, y_tr, score_te, g):
    """Средний балл + пороги, подобранные на обучающей выборке (жадно, слева направо)."""
    cuts = []
    for l in range(1, g):
        cand = np.unique(score_tr)
        best = max(cand, key=lambda c: np.mean((score_tr >= c) == (y_tr >= l)))
        cuts.append(best)
    cuts = np.maximum.accumulate(cuts)
    return np.sum(score_te[:, None] >= np.asarray(cuts)[None, :], axis=1)


def run_sorting_job(args):
    factor, level, seed = args
    base = dict(DEFAULT, n_objects=150)
    data = make_data(factor, level, seed, base)
    if factor == "n_objects":
        data = make_data(None, None, seed, dict(base, n_objects=int(level)))
    K, bl = data.counts()
    V = data.vote_counts()
    yexp = data.majority_class("median")
    ytrue = data.truth["ordinal_class"]
    g = data.n_classes
    idx = np.arange(data.n_objects)
    try:
        tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=yexp)
    except ValueError:
        tr, te = train_test_split(idx, test_size=0.3, random_state=seed)
    ms = mean_scores(data).mean(1)
    rows, cms = [], {}
    methods = {
        "П: МАСКА-каскад (d11, все разбиения)": lambda: oc.CascadeMASKA(g, objective="d11", partitions="all"),
        "П*: МАСКА-каскад (d11, пороговые)": lambda: oc.CascadeMASKA(g, objective="d11", partitions="threshold"),
        "М: порядковая МАСКА": lambda: oc.OrdinalMASKA(g),
        "М: профиль W1": lambda: oc.ProfileSorter("wasserstein"),
        "П: профиль d11 (сумма)": lambda: oc.ProfileSorter("d11"),
    }
    for name, mk in methods.items():
        t = time.perf_counter()
        model = mk()
        coverage = 1.0
        if isinstance(model, oc.ProfileSorter):
            model.fit(K[tr], bl, yexp[tr])
            pred = model.predict(K[te])
        elif isinstance(model, oc.CascadeMASKA):
            model.fit(K[tr], bl, V[tr], yexp[tr])
            pred, unres = model.predict(K[te], return_unresolved=True)
            coverage = 1 - unres.mean()
        else:
            model.fit(K[tr], bl, V[tr], yexp[tr])
            pred = model.predict(K[te])
        dt = time.perf_counter() - t
        rows.append({"factor": factor, "level": level, "seed": seed, "method": name,
                     "accuracy": np.mean(pred == ytrue[te]), "MAE": np.mean(np.abs(pred - ytrue[te])),
                     "accuracy_vs_experts": np.mean(pred == yexp[te]), "coverage": coverage, "time_s": dt})
        cms[name] = confusion_matrix(ytrue[te], pred, labels=list(range(g)))
    pred = threshold_baseline(ms[tr], yexp[tr], ms[te], g)
    rows.append({"factor": factor, "level": level, "seed": seed, "method": "Б: средний балл + пороги",
                 "accuracy": np.mean(pred == ytrue[te]), "MAE": np.mean(np.abs(pred - ytrue[te])),
                 "accuracy_vs_experts": np.mean(pred == yexp[te]), "coverage": 1.0, "time_s": np.nan})
    cms["Б: средний балл + пороги"] = confusion_matrix(ytrue[te], pred, labels=list(range(g)))
    return rows, (factor, level, cms)


# ------------------------------------------------------------------ ранжирование
def run_ranking_job(args):
    factor, level, seed = args
    data = make_data(factor, level, seed)
    K, bl = data.counts()
    latent = data.truth["latent_score"]
    n_r = data.n_experts
    res = {
        "П: лексикографическое (S¹,S²,…)": oc.lexicographic_rank(K, bl)["rank"].to_numpy(),
        "П: d11 до идеала": oc.reference_distance_rank(K, bl, "d11", "ideal", n_raters=n_r)[1],
        "П: d11 от антиидеала": oc.reference_distance_rank(K, bl, "d11", "anti", n_raters=n_r)[1],
        "П(2010-е): отн. близость d11 (ARAMIS)": oc.relative_closeness_rank(K, bl, "d11", n_raters=n_r)[1],
        "М: W1 до идеала": oc.wasserstein_rank(K, bl)[1],
        "М: доминирование + W1": oc.dominance_rank(K, bl)[1],
        "Б: средний балл": (lambda s: np.unique(-np.round(s, 12), return_inverse=True)[1] + 1)(
            mean_scores(data).mean(1)),
    }
    rows = []
    for name, r in res.items():
        ag = oc.rank_agreement(r, -latent)
        rows.append({"factor": factor, "level": level, "seed": seed, "method": name,
                     "kendall_tau": ag["kendall_tau"], "spearman_rho": ag["spearman_rho"],
                     "tie_fraction": oc.tie_fraction(r)})
    return rows


# ------------------------------------------------------------------ устойчивость
def run_stability_job(seed):
    data = make_data(None, None, seed)
    K, bl = data.counts()
    k = data.params["n_clusters"]
    base = {n: fn(K, bl, data, k, seed) for n, (fn, _) in CLUSTER_METHODS.items()}
    rows = []
    for b in range(10):
        d2 = oc.resample_experts(data, random_state=1000 * seed + b)
        K2, _ = d2.counts()
        for n, (fn, _) in CLUSTER_METHODS.items():
            lab = fn(K2, bl, d2, k, seed)
            rows.append({"seed": seed, "boot": b, "method": n, "ARI_to_original": adjusted_rand_score(base[n], lab),
                         "ARI_to_truth": adjusted_rand_score(data.truth["cluster"], lab)})
    return rows


# ------------------------------------------------------------------ абляция: метрика × связь
def run_ablation_job(args):
    noise, seed = args
    data = make_data("noise", noise, seed)
    K, bl = data.counts()
    rows = []
    for metric in ["d11", "d31", "tv", "wasserstein"]:
        for link in ["aggregate", "single", "complete", "average"]:
            tb = "first" if link == "aggregate" else "lexicographic"
            lab = oc.MultisetAgglomerative(metric, link, "sum", tie_break=tb, n_clusters=3).fit_predict(K, bl)
            rows.append({"noise": noise, "seed": seed, "metric": metric, "linkage": link,
                         "ARI": adjusted_rand_score(data.truth["cluster"], lab)})
    return rows


# ------------------------------------------------------------------ масштабирование
def run_scaling(seeds=3):
    rows = []
    for n in [50, 100, 200, 400, 800]:
        for seed in range(seeds):
            data = make_data("n_objects", n, seed)
            K, bl = data.counts()
            V = data.vote_counts()
            y = data.majority_class()
            jobs = {
                "П: d11 + сумма": lambda: oc.MultisetAgglomerative("d11", "aggregate").fit(K, bl),
                "М: W1 + average": lambda: oc.MultisetAgglomerative("wasserstein", "average",
                                                                    tie_break="lexicographic").fit(K, bl),
                "П: k-медоиды d11": lambda: oc.MultisetPartitioning(3, "d11", n_init=5, random_state=0).fit(K, bl),
                "М: k-медоиды W1": lambda: oc.MultisetPartitioning(3, "wasserstein", n_init=5,
                                                                   random_state=0).fit(K, bl),
                "П: МАСКА-каскад": lambda: oc.CascadeMASKA(3, objective="d11").fit(K, bl, V, y),
                "М: порядковая МАСКА": lambda: oc.OrdinalMASKA(3).fit(K, bl, V, y),
                "М: матрица W1": lambda: oc.pairwise_distances(K, "wasserstein", bl),
                "П: матрица d11": lambda: oc.pairwise_distances(K, "d11", bl),
            }
            for name, job in jobs.items():
                tracemalloc.start()
                t = time.perf_counter()
                job()
                dt = time.perf_counter() - t
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rows.append({"n_objects": n, "seed": seed, "method": name, "time_s": dt,
                             "peak_memory_mb": peak / 2 ** 20})
    return rows


def summarize(df, keys, metrics, name):
    s = df.groupby(keys)[metrics].agg(["mean", "std"]).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(OUT / f"{name}_summary.csv", index=False)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", default="clustering,sorting,ranking,stability,ablation,scaling")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    a = ap.parse_args()
    todo = a.only.split(",")
    seeds = range(a.seeds)
    jobs = [(f, l, s) for f, levels in FACTORS.items() for l in levels for s in seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        if "clustering" in todo:
            t = time.time()
            rows = [r for res in ex.map(run_clustering_job, jobs, chunksize=4) for r in res]
            df = pd.DataFrame(rows)
            df.to_csv(OUT / "exp_clustering.csv", index=False)
            summarize(df, ["factor", "level", "method"], ["ARI", "NMI", "silhouette_W1", "silhouette_own",
                                                          "time_s"], "exp_clustering")
            print(f"clustering: {len(df)} строк, {time.time()-t:.0f} с")
        if "sorting" in todo:
            t = time.time()
            sjobs = [(f, l, s) for f, l, s in jobs if f in
                     ("n_objects", "n_experts", "noise", "missing_rate", "contradiction", "min_group_size",
                      "n_grades")]
            res = list(ex.map(run_sorting_job, sjobs, chunksize=4))
            df = pd.DataFrame([r for rows, _ in res for r in rows])
            df.to_csv(OUT / "exp_sorting.csv", index=False)
            summarize(df, ["factor", "level", "method"], ["accuracy", "MAE", "accuracy_vs_experts", "coverage"],
                      "exp_sorting")
            # матрицы ошибок при значениях по умолчанию (noise=0.8), сумма по повторам
            cm_rows = []
            for rows, (f, l, cms) in res:
                if f == "noise" and l == 1.0:
                    for m, cm in cms.items():
                        for i in range(cm.shape[0]):
                            for j in range(cm.shape[1]):
                                cm_rows.append({"method": m, "true": i, "pred": j, "count": int(cm[i, j])})
            pd.DataFrame(cm_rows).groupby(["method", "true", "pred"])["count"].sum().reset_index().to_csv(
                OUT / "exp_sorting_confusion_noise1.csv", index=False)
            print(f"sorting: {len(df)} строк, {time.time()-t:.0f} с")
        if "ranking" in todo:
            t = time.time()
            rjobs = [(f, l, s) for f, l, s in jobs if f not in ("n_objects",)]
            df = pd.DataFrame([r for res in ex.map(run_ranking_job, rjobs, chunksize=8) for r in res])
            df.to_csv(OUT / "exp_ranking.csv", index=False)
            summarize(df, ["factor", "level", "method"], ["kendall_tau", "spearman_rho", "tie_fraction"],
                      "exp_ranking")
            print(f"ranking: {len(df)} строк, {time.time()-t:.0f} с")
        if "stability" in todo:
            t = time.time()
            df = pd.DataFrame([r for res in ex.map(run_stability_job, list(seeds)) for r in res])
            df.to_csv(OUT / "exp_stability.csv", index=False)
            summarize(df, ["method"], ["ARI_to_original", "ARI_to_truth"], "exp_stability")
            print(f"stability: {len(df)} строк, {time.time()-t:.0f} с")
        if "ablation" in todo:
            t = time.time()
            ajobs = [(nz, s) for nz in (0.6, 1.0, 1.5) for s in seeds]
            df = pd.DataFrame([r for res in ex.map(run_ablation_job, ajobs) for r in res])
            df.to_csv(OUT / "exp_ablation.csv", index=False)
            summarize(df, ["noise", "metric", "linkage"], ["ARI"], "exp_ablation")
            print(f"ablation: {len(df)} строк, {time.time()-t:.0f} с")
    if "scaling" in todo:
        t = time.time()
        df = pd.DataFrame(run_scaling())
        df.to_csv(OUT / "exp_scaling.csv", index=False)
        summarize(df, ["n_objects", "method"], ["time_s", "peak_memory_mb"], "exp_scaling")
        print(f"scaling: {len(df)} строк, {time.time()-t:.0f} с")


if __name__ == "__main__":
    main()
