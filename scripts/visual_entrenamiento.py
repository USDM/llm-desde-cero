"""Genera docs/visual/entrenamiento.html: entrenar con TinyStories, en una página con scroll por bloques.

Usa los números REALES de scripts/fabrica_entrenamiento_modelo.py y del entrenamiento
real de runs/tiny y las piezas comunes de scripts/plantillas/base_visual.{css,js}.

Uso:  uv run python scripts/visual_entrenamiento.py [carpeta_del_entrenamiento]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fabrica_entrenamiento_modelo import ROOT, compute  # noqa: E402

TEMPLATES = Path(__file__).parent / "plantillas"
OUTPUT = Path(__file__).parent.parent / "docs" / "visual" / "entrenamiento.html"

if __name__ == "__main__":
    data = compute(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "tiny")
    html = (TEMPLATES / "visual_entrenamiento.html").read_text(encoding="utf-8")
    html = html.replace("__BASE_CSS__", (TEMPLATES / "base_visual.css").read_text(encoding="utf-8"))
    html = html.replace("__BASE_JS__", (TEMPLATES / "base_visual.js").read_text(encoding="utf-8"))
    html = html.replace("__DATOS__", json.dumps(data, ensure_ascii=False))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Escrito {OUTPUT}")
