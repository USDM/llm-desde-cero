"""La fábrica del PR de la suite del Transformer (TK-transformer-1).

Este PR no implementa el modelo: escribe las promesas. Lo que sí funciona ya es:

    A. El vigilante de atajos (tests/test_sin_atajos.py): dotted_name → find_shortcuts.
    B. Las marcas de «pendiente» (tests/conftest.py): pendiente, pendiente_comando, tiny_model_config.
    C. El mapa de promesas: qué test comprueba qué, y en qué ticket se cumple
       (sacado de los propios ficheros de test, no escrito a mano).

Uso:  uv run python scripts/fabrica_suite_transformer.py
"""

import ast
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from conftest import pendiente, pendiente_comando, tiny_model_config  # noqa: E402
from test_sin_atajos import CHECKED_FOLDERS, dotted_name, find_shortcuts  # noqa: E402

CHEATING_EXAMPLE = '''import torch.nn.functional as F
from torch import nn

class Capa(nn.Module):
    def __init__(self):
        super().__init__()
        self.proyeccion = nn.Linear(4, 4)      # atajo: la Linear de PyTorch
    def forward(self, x):
        # nn.Linear en un comentario no cuenta
        return x.softmax(dim=-1)               # atajo: el softmax de PyTorch
'''


def print_station(number: str, functions: str, enters: str, leaves: str) -> None:
    print(f"\n━━ Estación {number} · {functions}")
    print(f"   entra: {enters}")
    print(f"   sale:  {leaves}\n")


def run_factory() -> None:
    print("\n══ A. EL VIGILANTE DE ATAJOS ══")
    print_station("A1", "ast.parse", "un fichero con trampas", "su árbol de sintaxis (el código, ya sin comentarios)")
    for number, line in enumerate(CHEATING_EXAMPLE.splitlines(), start=1):
        print(f"   {number:>2} │ {line}")
    tree = ast.parse(CHEATING_EXAMPLE)

    print_station("A2", "dotted_name", "cada nodo «algo.algo» del árbol", "su nombre con puntos")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and dotted_name(node):
            print(f"   línea {node.lineno}: {dotted_name(node)}")

    print_station("A3", "find_shortcuts", "el fichero", "la lista de atajos encontrados")
    with tempfile.TemporaryDirectory() as folder:
        cheating_file = Path(folder) / "trampa.py"
        cheating_file.write_text(CHEATING_EXAMPLE, encoding="utf-8")
        for problem in find_shortcuts(cheating_file):
            print(f"   ✗ {problem}")
    print("   (el comentario de la línea 9 no aparece: el árbol de sintaxis no tiene comentarios)")

    print_station("A4", "find_shortcuts sobre el código real", "src/llm/model y src/llm/training", "ningún atajo")
    for folder in CHECKED_FOLDERS:
        for path in sorted(folder.glob("*.py")):
            problems = find_shortcuts(path)
            print(f"   {'✓' if not problems else '✗'} {folder.name}/{path.name}" + (f"  {problems}" if problems else ""))

    print("\n══ B. LAS MARCAS DE «PENDIENTE» ══")
    print_station("B1", "pendiente(n) / pendiente_comando(n)", "un número de ticket", "una marca xfail estricta")
    for marker in (pendiente(2), pendiente_comando(6)):
        mark = marker.mark
        print(f"   xfail(strict={mark.kwargs['strict']}, raises={mark.kwargs.get('raises', '—').__name__ if 'raises' in mark.kwargs else '—'}, reason={mark.kwargs['reason']!r})")
    print("   pendiente: solo cuenta como «esperado» el NotImplementedError del esqueleto.")
    print("   pendiente_comando: para comandos en otro proceso, donde ese error no llega al test.")

    print_station("B2", "tiny_model_config", "nada", "la configuración minúscula de los tests")
    print(f"   {tiny_model_config()}")

    print("\n══ C. EL MAPA DE PROMESAS (leído de los tests) ══")
    print_station("C1", "ast sobre tests/test_t*.py", "los ficheros de test", "cada promesa con su ticket")
    for test_file in sorted((ROOT / "tests").glob("test_t*_*.py")):
        test_tree = ast.parse(test_file.read_text(encoding="utf-8"))
        for node in test_tree.body:
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            ticket = next(
                (decorator.args[0].value for decorator in node.decorator_list
                 if isinstance(decorator, ast.Call) and dotted_name(decorator.func) in ("pendiente", "pendiente_comando")),
                "—",
            )
            promise = (ast.get_docstring(node) or "").split("\n")[0]
            print(f"   TK-{ticket} · {node.name}" + (f"\n          {promise}" if promise else ""))


if __name__ == "__main__":
    run_factory()
