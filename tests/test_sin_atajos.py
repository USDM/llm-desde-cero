"""R-sin-atajos / AC-sin-atajos: el modelo y el entrenamiento no usan piezas hechas de PyTorch.

Mira el código (no los comentarios ni los docstrings) con el analizador de Python (ast).
"""

import ast
from pathlib import Path

import pytest

SOURCE_ROOT = Path(__file__).parent.parent / "src" / "llm"
CHECKED_FOLDERS = [SOURCE_ROOT / "model", SOURCE_ROOT / "training"]
CHECKED_FILES = [SOURCE_ROOT / "evaluation.py", SOURCE_ROOT / "device.py", SOURCE_ROOT / "compare.py"]  # fases 4 y 3

FORBIDDEN_NAMES = {
    "nn.Linear", "nn.Embedding", "nn.RMSNorm", "nn.LayerNorm", "nn.MultiheadAttention",
    "nn.CrossEntropyLoss", "nn.SiLU", "torch.softmax", "torch.sigmoid", "torch.rms_norm",
    "clip_grad_norm_", "scaled_dot_product_attention", "cross_entropy",
}
FORBIDDEN_MODULES = ("torch.nn.functional", "torch.optim")
FORBIDDEN_METHODS = {"softmax", "log_softmax", "sigmoid"}  # tensor.softmax(...)


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def find_shortcuts(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    own_function_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            module = node.module if isinstance(node, ast.ImportFrom) else None
            imported = [module] if module else [alias.name for alias in node.names]
            if any(name and name.startswith(FORBIDDEN_MODULES) for name in imported):
                problems.append(f"{path.name}:{node.lineno} importa {imported}")
        if isinstance(node, ast.Attribute):
            name = dotted_name(node)
            if any(name == forbidden or name.endswith("." + forbidden) for forbidden in FORBIDDEN_NAMES):
                problems.append(f"{path.name}:{node.lineno} usa {name}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in FORBIDDEN_METHODS and node.func.attr not in own_function_names:
                problems.append(f"{path.name}:{node.lineno} llama a .{node.func.attr}()")
    return sorted(problems, key=lambda problem: int(problem.split(":")[1].split()[0]))


@pytest.mark.parametrize("path", [p for folder in CHECKED_FOLDERS for p in sorted(folder.glob("*.py"))] + CHECKED_FILES, ids=lambda p: p.name)
def test_sin_piezas_hechas_de_pytorch(path):
    assert find_shortcuts(path) == []


def test_el_detector_encuentra_atajos(tmp_path):
    """El vigilante también se vigila: un fichero con atajos tiene que dar problemas."""
    cheating = tmp_path / "trampa.py"
    cheating.write_text(
        "import torch.nn.functional as F\nfrom torch import nn\n"
        "layer = nn.Linear(2, 2)\nprobabilities = scores.softmax(dim=-1)\n# nn.Linear en un comentario no cuenta\n",
        encoding="utf-8",
    )
    problems = find_shortcuts(cheating)
    assert len(problems) == 3
