"""Извлечение исходных таблиц из статей А.Б. Петровского (2009, ч.1 и ч.2) в CSV.

Использование:
    pdftotext -layout iipr536.pdf part1.txt
    pdftotext -layout iipr544.pdf part2.txt
    python extract_author_tables.py part1.txt part2.txt  [выходной_каталог]

Скрипт ищет строки таблиц по меткам объектов (A1..A10, Ya, Yb, d11, Vs) в тексте,
полученном утилитой pdftotext, и сохраняет числа без изменений. Сами статьи в
пакет не включены (авторские права); включены только полученные CSV.
"""
import re
import sys
from pathlib import Path

import pandas as pd

NUM = re.compile(r"-?\d+(?:,\d+)?")


LABEL = re.compile(r"\b(?:A\d+|Ya|Yb)\b")


def nums(line):
    """Числа строки таблицы; метки объектов (A1, Ya, ...) соседней таблицы удаляются."""
    line = LABEL.sub(" ", line)
    return [float(x.replace(",", ".")) for x in NUM.findall(line)]


def find_block(lines, header_regex, n_rows, start=0):
    for i in range(start, len(lines)):
        if re.search(header_regex, lines[i]):
            return i
    raise ValueError(f"не найден заголовок {header_regex}")


def obj_rows(lines, i0, labels, expect):
    """Строки, начинающиеся с метки объекта; число чисел после метки = expect."""
    out = {}
    for line in lines[i0:i0 + 80]:
        m = re.match(r"\s*(A\d+|Ya|Yb)\s+(.*)", line)
        if m and m.group(1) in labels and m.group(1) not in out:
            vals = nums(m.group(2))
            if len(vals) >= expect:
                out[m.group(1)] = vals[:expect]
        if len(out) == len(labels):
            break
    return out


def main(p1, p2, outdir):
    outdir = Path(outdir)
    L1 = Path(p1).read_text(encoding="utf-8").splitlines()
    L2 = Path(p2).read_text(encoding="utf-8").splitlines()
    A = [f"A{i}" for i in range(1, 11)]
    grades = [f"x{j}" for j in range(1, 6)]
    crit = [f"Q{s}" for s in range(1, 9)]
    hyp = [f"x{s}{e}" for s in range(1, 9) for e in range(1, 6)]

    # Табл. 1 и 2 (ч.1, с.7): в одной строке 8 оценок (Q) и 5 кратностей (L)
    i = find_block(L1, r"Табл\. 1\. Таблица данных Q", 0)
    rows = obj_rows(L1, i, A, 13)
    pd.DataFrame([rows[a][:8] for a in A], index=A, columns=crit).astype(int).to_csv(
        outdir / "petrovsky2009_table1_Q.csv", index_label="object")
    pd.DataFrame([rows[a][8:] for a in A], index=A, columns=grades).astype(int).to_csv(
        outdir / "petrovsky2009_table2_L.csv", index_label="object")

    # Табл. 3 и 4 (ч.1, с.9): две версии каждого объекта
    i = find_block(L1, r"Таблица 3\. Таблица данных Q#", 0)
    recs3, recs4 = [], []
    cur = None
    for line in L1[i + 1:i + 30]:
        m = re.match(r"\s*(A\d+)\s+(.*)", line)
        vals = nums(m.group(2)) if m else nums(line)
        if m:
            cur = m.group(1)
            ver = 1
        elif cur and len(vals) == 13:
            ver = 2
        else:
            continue
        if len(vals) != 13:
            continue
        recs3.append([cur, ver] + vals[:8])
        recs4.append([cur, ver] + vals[8:])
    pd.DataFrame(recs3, columns=["object", "version"] + crit).astype({c: int for c in crit}).to_csv(
        outdir / "petrovsky2009_table3_Qsharp.csv", index=False)
    pd.DataFrame(recs4, columns=["object", "version"] + grades).astype({c: int for c in grades}).to_csv(
        outdir / "petrovsky2009_table4_Lsharp.csv", index=False)

    # Табл. 5 (ч.1, с.9): K — 40 столбцов
    i = find_block(L1, r"Таблица 5\. Таблица данных K", 0)
    rows = obj_rows(L1, i, A, 40)
    pd.DataFrame([rows[a] for a in A], index=A, columns=hyp).astype(int).to_csv(
        outdir / "petrovsky2009_table5_K.csv", index_label="object")

    # Табл. 6 (ч.2, с.8): L' = L + ra, rb
    i = find_block(L2, r"Табл\. 6\. Таблица решений L", 0)
    rows = obj_rows(L2, i, A, 7)
    pd.DataFrame([rows[a] for a in A], index=A, columns=grades + ["ra", "rb"]).astype(int).to_csv(
        outdir / "petrovsky2009_table6_Lprime.csv", index_label="object")
    # Табл. 7: агрегированная таблица M
    i = find_block(L2, r"Табл\. 7\. Агрегированная таблица", 0)
    rows = obj_rows(L2, i, ["Ya", "Yb"], 7)
    pd.DataFrame([rows["Ya"], rows["Yb"]], index=["Ya", "Yb"], columns=grades + ["ra", "rb"]).astype(
        int).to_csv(outdir / "petrovsky2009_table7_M.csv", index_label="class")

    # Табл. 8 (ч.2, с.10): K' — 40 + 2 столбца
    i = find_block(L2, r"Табл\. 8\. Таблица решений K", 0)
    rows = obj_rows(L2, i, A, 42)
    pd.DataFrame([rows[a] for a in A], index=A, columns=hyp + ["ra", "rb"]).astype(int).to_csv(
        outdir / "petrovsky2009_table8_Kprime.csv", index_label="object")
    # Табл. 9: агрегированная M
    i = find_block(L2, r"Табл\. 9\. Агрегированная таблица", 0)
    rows = obj_rows(L2, i, ["Ya", "Yb"], 42)
    pd.DataFrame([rows["Ya"], rows["Yb"]], index=["Ya", "Yb"], columns=hyp + ["ra", "rb"]).astype(
        int).to_csv(outdir / "petrovsky2009_table9_M.csv", index_label="class")

    # Табл. 10 (ч.2, с.11): агрегированные данные конкурса ВТСП — (ii) и (iii)
    i = find_block(L2, r"Табл\. 10\. Таблицы решений", 0)
    cols10 = (["x11", "x12", "x13", "x21", "x22", "x23", "x31", "x32", "x33", "x41", "x42", "x43",
               "x44", "x51", "x52", "x53", "x54", "x61", "x62", "x63", "ra", "rb"])
    ya = yb = d11 = vs = None
    for line in L2[i:i + 20]:
        s = line.strip()
        if s.startswith("Ya"):
            ya = nums(s[2:])
        elif s.startswith("Yb"):
            yb = nums(s[2:])
        elif s.startswith("d11"):
            d11 = nums(s[3:])
        elif s.startswith("Vs"):
            vs = nums(s[2:])
    pd.DataFrame([ya, yb], index=["Ya", "Yb"], columns=cols10).astype(int).to_csv(
        outdir / "petrovsky2009_table10_M_htsc.csv", index_label="class")
    pd.DataFrame({"criterion": [f"Q{s}" for s in range(1, 7)] + ["R"],
                  "d11_reported": d11,
                  "Vs_reported": vs + [None]}).to_csv(
        outdir / "petrovsky2009_table10_iii_reported.csv", index=False)
    print("Таблицы сохранены в", outdir.resolve())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else Path(__file__).parent)
