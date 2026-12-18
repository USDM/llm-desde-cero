"""Genera docs/visual/fase4-promesas.html: las promesas de la fase 4 y cómo se comprobarán.

Lee los propios tests (tests/test_f4_inferencia.py) para el mapa de promesas, y usa las piezas
comunes de scripts/plantillas/base_visual.{css,js}.

Uso:  uv run python scripts/visual_suite_inferencia.py
"""

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
TEMPLATES = ROOT / "scripts" / "plantillas"
OUTPUT = ROOT / "docs" / "visual" / "fase4-promesas.html"
TESTS = ROOT / "tests" / "test_f4_inferencia.py"
MARKERS = ("pendiente_f4", "pendiente_comando_f4")


def read_promises() -> list[dict]:
    promises = []
    for node in ast.parse(TESTS.read_text(encoding="utf-8")).body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
            continue
        ticket = next((d.args[0].value for d in node.decorator_list
                       if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in MARKERS), None)
        promises.append({"test": node.name, "ticket": ticket, "promesa": (ast.get_docstring(node) or "").split("\n")[0],
                         "linea": node.lineno})
    return promises


def pytest_summary() -> str:
    result = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, cwd=ROOT)
    return result.stdout.strip().splitlines()[-1]


if __name__ == "__main__":
    data = {"palabras": ["x"], "promesas": read_promises(), "pytest": pytest_summary(),
            "ln10000": math.log(10000), "velocidad_sin_cache": 55, "perplejidad_actual": 22.9}
    html = (TEMPLATES / "visual_suite_inferencia.html").read_text(encoding="utf-8")
    html = html.replace("__BASE_CSS__", (TEMPLATES / "base_visual.css").read_text(encoding="utf-8"))
    html = html.replace("__BASE_JS__", (TEMPLATES / "base_visual.js").read_text(encoding="utf-8"))
    html = html.replace("__DATOS__", json.dumps(data, ensure_ascii=False))
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Escrito {OUTPUT} · {len(data['promesas'])} promesas · {data['pytest']}")
