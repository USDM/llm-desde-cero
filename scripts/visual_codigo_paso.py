"""Genera las páginas «El código, paso a paso» (docs/visual/codigo-<slug>.html), una por función.

Cada módulo scripts/codigo_paso/pNN_*.py recorre su función con un ejemplo real y comprueba que el
resultado coincide con la función del repositorio.

Uso:  uv run python scripts/visual_codigo_paso.py            # todas
      uv run python scripts/visual_codigo_paso.py p02 p05    # solo esas
"""

import importlib
import sys
from pathlib import Path

AQUI = Path(__file__).parent / "codigo_paso"
sys.path.insert(0, str(AQUI))

if __name__ == "__main__":
    pedidas = sys.argv[1:]
    for modulo in sorted(p.stem for p in AQUI.glob("p[0-9][0-9]_*.py")):
        if pedidas and not any(modulo.startswith(x) for x in pedidas):
            continue
        traza = importlib.import_module(modulo).construir()
        salida = traza.escribir()
        print(f"{modulo}: {salida.name} · {len(traza.eventos)} pasos ✓")
