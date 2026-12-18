"""El mapa de promesas de la fase 4 (TK-inferencia-1), leído de los propios tests.

Uso:  uv run python scripts/fabrica_suite_inferencia.py
"""

import ast
from pathlib import Path

TESTS = Path(__file__).parent.parent / "tests" / "test_f4_inferencia.py"
MARKERS = ("pendiente_f4", "pendiente_comando_f4")


def marker_ticket(node: ast.FunctionDef) -> str:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id in MARKERS:
            return str(decorator.args[0].value)
    return "—"


if __name__ == "__main__":
    tree = ast.parse(TESTS.read_text(encoding="utf-8"))
    by_ticket: dict[str, list[tuple[str, str]]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            promise = (ast.get_docstring(node) or "").split("\n")[0]
            by_ticket.setdefault(marker_ticket(node), []).append((node.name, promise))
    titles = {"2": "KV cache", "3": "top-k y top-p", "4": "perplejidad, examen y llm.evaluate"}
    for ticket in sorted(by_ticket):
        print(f"\n━━ TK-inferencia-{ticket} · {titles.get(ticket, '')}")
        for name, promise in by_ticket[ticket]:
            print(f"   {name}" + (f"\n        {promise}" if promise else ""))
