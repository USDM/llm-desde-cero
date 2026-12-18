"""Comando `python -m llm.compare`: varios entrenamientos en una tabla.

    uv run python -m llm.compare --runs runs/lr-* --out resultados/barrido.json

Esqueleto de TK-gpu-1: se implementa en TK-gpu-4.
"""

from pathlib import Path


def summarize_run(run_dir: Path) -> dict:
    """Una fila: nombre, parámetros, tokens vistos, pérdida de validación final, minutos y ajustes."""
    raise NotImplementedError("TK-gpu-4")


def main() -> int:
    raise NotImplementedError("TK-gpu-4")


if __name__ == "__main__":
    raise SystemExit(main())
