"""Иллюстративный пример статьи (табл. 2): меры близости для A4, A8 и 2A4.

Объекты A4 и A8 взяты из табл. 2 статьи Петровского (2009, ч. 1): кратности оценок «1»…«5»
по восьми признакам. 2A4 — тот же объект A4, оценённый дважды.
Запуск: python examples/article_example.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster as oc  # noqa: E402
from ordinalcluster.datasets import load_petrovsky_table2  # noqa: E402

L = load_petrovsky_table2()
A4, A8 = L.loc["A4"].to_numpy(float), L.loc["A8"].to_numpy(float)
pairs = {"A4, A8": (A4, A8), "A4, 2A4": (A4, 2 * A4)}
rows = []
for name, (a, b) in pairs.items():
    I, U = np.minimum(a, b).sum(), np.maximum(a, b).sum()      # пересечение и объединение
    rows.append({
        "пара": name, "I": I, "U": U,
        "d11": oc.distance(a, b, "d11"),
        "d31": oc.distance(a, b, "d31"),
        "Жаккар": oc.distance(a, b, "jaccard"),
        "Отиаи": oc.distance(a, b, "ochiai"),
        "W1": oc.distance(a, b, "wasserstein", [5]),
        "d_ord": oc.distance(a, b, "ordinal_d11", [5]),
        "d_λ (λ=0,1)": oc.distance(a, b, "dlambda", [5], lam=0.1),
    })
tab = pd.DataFrame(rows).round(3)
print(tab.to_string(index=False))
out = ROOT / "results" / "article"
out.mkdir(parents=True, exist_ok=True)
tab.to_csv(out / "illustrative_example.csv", index=False)
print("Сохранено:", out / "illustrative_example.csv")
