"""Единая точка запуска: проверка авторских примеров, пример статьи и эксперименты статьи.

Запуск:  python main.py            — всё по порядку (около 10 секунд)
         python main.py --seeds 5  — эксперименты с меньшим числом повторов
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(title, args):
    print(f"\n=== {title} ===", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    # 1. Авторские примеры Петровского (табл. 1–10 статей 2009 г.) и все утверждения статьи — тесты
    step("Тесты: авторские примеры и меры статьи", ["-m", "pytest", "-q", "tests"])
    # 2. Иллюстративный пример статьи (табл. 2): A4, A8 и 2A4
    step("Иллюстративный пример (табл. 2 статьи)", ["examples/article_example.py"])
    # 3. Эксперименты статьи (табл. 3 и результаты МАСКА) -> results/article/
    step("Эксперименты статьи", ["experiments/article_experiments.py", "--seeds", str(a.seeds)])
    print("\nГотово. Выходные данные: results/article/")
