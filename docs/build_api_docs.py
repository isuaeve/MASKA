"""Генерация docs/API.md из строк документации модулей пакета."""
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ordinalcluster  # noqa: E402

mods = ["multisets", "distances", "clustering", "sorting", "ranking", "datasets", "visualization", "validation"]
out = ["# Справочник API OrdinalCluster\n", "Сгенерировано автоматически из строк документации (`docs/build_api_docs.py`).\n"]
for name in mods:
    mod = __import__(f"ordinalcluster.{name}", fromlist=[name])
    out.append(f"\n## Модуль `ordinalcluster.{name}`\n")
    out.append((inspect.getdoc(mod) or "") + "\n")
    for nm, obj in inspect.getmembers(mod, lambda o: (inspect.isclass(o) or inspect.isfunction(o))
                                      and o.__module__ == mod.__name__):
        if nm.startswith("_"):
            continue
        try:
            sig = str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = "(...)"
        out.append(f"\n### `{nm}{sig}`\n")
        out.append((inspect.getdoc(obj) or "—") + "\n")
        if inspect.isclass(obj):
            for mn, meth in inspect.getmembers(obj, inspect.isfunction):
                if mn.startswith("_") or meth.__qualname__.split(".")[0] != obj.__name__:
                    continue
                out.append(f"* `{mn}{inspect.signature(meth)}` — {(inspect.getdoc(meth) or '').splitlines()[0] if inspect.getdoc(meth) else ''}")
            out.append("")
(ROOT / "docs" / "API.md").write_text("\n".join(out), encoding="utf-8")
print("docs/API.md:", len(out), "блоков")
