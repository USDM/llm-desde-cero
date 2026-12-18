"""Comando `python -m llm.evaluate`: cuánto mejoró el modelo en cada checkpoint.

    uv run python -m llm.evaluate --run runs/tiny

Imprime una fila por checkpoint (pérdida, perplejidad, examen top-1 y top-5, segundos) y la
guarda en evaluation.json dentro de la carpeta del entrenamiento.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from llm.device import pick_device
from llm.evaluation import EXAM_QUESTIONS, NUMBER_OF_WINDOWS, build_cloze_exam, perplexity, score_cloze_exam
from llm.generate import load_trained_model
from llm.training.data import VALIDATION_FILENAME, load_tokens

RESULTS_FILENAME = "evaluation.json"


def checkpoint_steps(run_dir: Path) -> list[int]:
    return sorted(int(path.stem.split("_")[1]) for path in run_dir.glob("step_*.pt"))


def run_evaluate(arguments: argparse.Namespace) -> None:
    run_dir = Path(arguments.run)
    run_file = run_dir / "run.json"
    if not run_file.is_file():
        raise FileNotFoundError(f"No existe {run_file}: ¿es la carpeta de un entrenamiento?")
    run = json.loads(run_file.read_text(encoding="utf-8"))
    validation_tokens = load_tokens(Path(run["data"]) / VALIDATION_FILENAME)
    steps = arguments.steps or checkpoint_steps(run_dir)
    device = pick_device(arguments.device)

    exam = None
    results = []
    print(f"{'paso':>6} {'pérdida':>9} {'perplejidad':>12} {'top-1':>7} {'top-5':>7} {'segundos':>9}")
    for step in steps:
        started_at = time.perf_counter()
        model, tokenizer, _ = load_trained_model(run_dir, step, device)
        if exam is None:  # el mismo examen para todos los checkpoints
            exam = build_cloze_exam(validation_tokens, tokenizer, arguments.questions)
        loss, value = perplexity(model, validation_tokens, arguments.windows, window=arguments.window)
        scores = score_cloze_exam(model, exam)
        seconds = time.perf_counter() - started_at
        results.append({"step": step, "loss": round(loss, 4), "perplexity": round(value, 2),
                        "top1": scores["top1"], "top5": scores["top5"], "seconds": round(seconds, 1)})
        print(f"{step:>6} {loss:>9.4f} {value:>12.1f} {scores['top1']:>7.0%} {scores['top5']:>7.0%} {seconds:>9.1f}")
    (run_dir / RESULTS_FILENAME).write_text(json.dumps({"windows": arguments.windows, "window": arguments.window, "questions": arguments.questions,
                                                        "results": results}, indent=2), encoding="utf-8")
    print(f"Guardado en {run_dir / RESULTS_FILENAME}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm.evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="carpeta del entrenamiento")
    parser.add_argument("--steps", type=int, nargs="*", help="qué checkpoints (por defecto, todos)")
    parser.add_argument("--windows", type=int, default=NUMBER_OF_WINDOWS, help="ventanas de validación para la perplejidad")
    parser.add_argument("--questions", type=int, default=EXAM_QUESTIONS, help="preguntas del examen")
    parser.add_argument("--window", type=int, default=None, help="largo de cada ventana (por defecto, el contexto del modelo; 128 para comparar)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="auto = la GPU si hay")
    return parser


def main() -> int:
    arguments = build_argument_parser().parse_args()
    try:
        run_evaluate(arguments)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
