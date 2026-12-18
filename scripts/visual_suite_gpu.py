"""Genera docs/visual/fase3-promesas.html: las promesas de la fase 3, la GPU y lo que costará.

Usa los datos de scripts/fabrica_suite_gpu.py (leídos de los propios tests y de la fórmula del
modelo) y las piezas comunes de scripts/plantillas/base_visual.{css,js}.

Uso:  uv run python scripts/visual_suite_gpu.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fabrica_suite_gpu import compute  # noqa: E402

TEMPLATES = Path(__file__).parent / "plantillas"
OUTPUT = Path(__file__).parent.parent / "docs" / "visual" / "fase3-promesas.html"

if __name__ == "__main__":
    data = compute()
    html = (TEMPLATES / "visual_suite_gpu.html").read_text(encoding="utf-8")
    html = html.replace("__BASE_CSS__", (TEMPLATES / "base_visual.css").read_text(encoding="utf-8"))
    html = html.replace("__BASE_JS__", (TEMPLATES / "base_visual.js").read_text(encoding="utf-8"))
    html = html.replace("__DATOS__", json.dumps(data, ensure_ascii=False))
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Escrito {OUTPUT} · {len(data['promesas'])} promesas · {data['pytest']}")
