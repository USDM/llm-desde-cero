"""Comando `python -m llm.compare`: varios entrenamientos en una tabla.

    uv run python -m llm.compare --runs runs/barrido/* --out resultados/barrido.json
    uv run python -m llm.compare --runs runs/barrido/* --best     # imprime LR=… BATCH=… del mejor

Una fila por entrenamiento: tamaño, parámetros, tokens vistos, pérdida de validación final,
minutos y velocidad. Lee solo run.json y metrics.jsonl (no hace falta cargar ningún modelo).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from llm.model.transformer import ModelConfig, expected_parameter_count


def summarize_run(run_dir: Path) -> dict:
    """Una fila: nombre, parámetros, tokens vistos, pérdida de validación final, minutos y ajustes."""
    run_dir = Path(run_dir)
    run_file, metrics_file = run_dir / "run.json", run_dir / "metrics.jsonl"
    if not run_file.is_file() or not metrics_file.is_file():
        raise FileNotFoundError(f"{run_dir} no parece un entrenamiento (faltan run.json o metrics.jsonl)")
    run = json.loads(run_file.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    config = ModelConfig(**run["model"])
    training = [r for r in records if "loss" in r]
    validation = [r for r in records if "val_loss" in r]
    final = next((r for r in reversed(validation) if r.get("final")), validation[-1] if validation else None)
    steps = max((r["step"] for r in training), default=0)
    settings = run["settings"]
    speeds = [r["tokens_per_s"] for r in training if "tokens_per_s" in r]
    return {
        "nombre": run_dir.name,
        "d_model": config.d_model, "capas": config.num_layers, "cabezas": config.num_heads, "d_ff": config.d_ff,
        "contexto": config.context_length,
        "parametros": expected_parameter_count(config),
        "pasos": steps,
        "tokens_vistos": steps * settings["batch_size"] * config.context_length,  # pasos × lote × contexto
        "validacion": final["val_loss"] if final else None,
        "minutos": round(max((r.get("elapsed_s", 0) for r in training), default=0) / 60, 2),
        "tokens_por_s": round(statistics.median(speeds)) if speeds else None,
        "lr": settings["max_learning_rate"], "lote": settings["batch_size"],
    }


def print_table(rows: list[dict]) -> None:
    print(f"{'entrenamiento':<22} {'parámetros':>12} {'tokens vistos':>14} {'lr':>8} {'lote':>5} {'validación':>11} {'minutos':>8} {'tokens/s':>10}")
    for row in rows:
        validation = f"{row['validacion']:.4f}" if row["validacion"] is not None else "—"
        speed = f"{row['tokens_por_s']:,}".replace(",", ".") if row["tokens_por_s"] else "—"
        print(f"{row['nombre']:<22} {row['parametros']:>12,} {row['tokens_vistos']:>14,} {row['lr']:>8g} {row['lote']:>5} {validation:>11} {row['minutos']:>8} {speed:>10}".replace(",", "."))


def best_row(rows: list[dict]) -> dict:
    measured = [row for row in rows if row["validacion"] is not None]
    if not measured:
        raise ValueError("Ningún entrenamiento tiene pérdida de validación")
    return min(measured, key=lambda row: row["validacion"])


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm.compare", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="carpetas de entrenamientos")
    parser.add_argument("--out", help="guardar la tabla en este JSON")
    parser.add_argument("--best", action="store_true", help="imprimir solo LR=… BATCH=… del de menor validación")
    return parser


def main() -> int:
    arguments = build_argument_parser().parse_args()
    try:
        rows = [summarize_run(Path(path)) for path in arguments.runs]
        if arguments.best:
            best = best_row(rows)
            print(f"LR={best['lr']:g} BATCH={best['lote']}")
            return 0
        print_table(rows)
        if arguments.out:
            Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
            Path(arguments.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Guardado en {arguments.out}")
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
