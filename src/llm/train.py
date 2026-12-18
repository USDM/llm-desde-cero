"""Comando `python -m llm.train`: entrenar el modelo con los cuentos preparados.

    uv run python -m llm.train --data data/tinystories-valid --out runs/tiny --max-minutes 15
    uv run python -m llm.train --out runs/tiny --resume          # seguir donde se quedó

En la carpeta del entrenamiento quedan:
    run.json         la configuración (modelo, ajustes, datos, tokenizador)
    metrics.jsonl    una línea por medida (paso, pérdida, learning rate, velocidad, validación)
    step_NNNNNN.pt   el progreso guardado (paso 0, cada 200 pasos y al terminar)
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from llm.model.transformer import ModelConfig, TransformerLM, count_parameters
from llm.tokenizer import Tokenizer
from llm.training.checkpoint import load_checkpoint, save_checkpoint
from llm.training.data import TRAIN_FILENAME, VALIDATION_FILENAME, load_tokens
from llm.training.loop import TrainingSettings, estimate_validation_loss, train_one_step
from llm.training.optimizer import AdamW

RUN_FILENAME = "run.json"
METRICS_FILENAME = "metrics.jsonl"


def checkpoint_path(run_dir: Path, step: int) -> Path:
    return run_dir / f"step_{step:06d}.pt"


def latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted(run_dir.glob("step_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No hay ningún checkpoint en {run_dir} para retomar")
    return checkpoints[-1]


def describe_new_run(arguments: argparse.Namespace) -> dict:
    data_dir = Path(arguments.data)
    for filename in (TRAIN_FILENAME, VALIDATION_FILENAME):
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(f"No encuentro {data_dir / filename}: prepara los datos con `python -m llm.data prepare`")
    vocab_size = len(Tokenizer.from_dir(arguments.tokenizer).vocab)
    settings = TrainingSettings(batch_size=arguments.batch_size, max_learning_rate=arguments.lr,
                                min_learning_rate=arguments.min_lr, warmup_steps=arguments.warmup, total_steps=arguments.steps)
    return {"model": asdict(ModelConfig(vocab_size=vocab_size)), "settings": asdict(settings), "data": str(data_dir),
            "tokenizer": str(arguments.tokenizer), "seed": arguments.seed}


def log_metrics(run_dir: Path, record: dict) -> None:
    with open(run_dir / METRICS_FILENAME, "a", encoding="utf-8") as metrics_file:
        metrics_file.write(json.dumps(record) + "\n")


def run_training(arguments: argparse.Namespace) -> None:
    run_dir = Path(arguments.out)
    if arguments.resume:
        run = json.loads((run_dir / RUN_FILENAME).read_text(encoding="utf-8"))
    else:
        run = describe_new_run(arguments)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / RUN_FILENAME).write_text(json.dumps(run, indent=2), encoding="utf-8")
        (run_dir / METRICS_FILENAME).unlink(missing_ok=True)

    config = ModelConfig(**run["model"])
    settings = TrainingSettings(**{**run["settings"], "betas": tuple(run["settings"]["betas"])})
    train_tokens = load_tokens(Path(run["data"]) / TRAIN_FILENAME)
    validation_tokens = load_tokens(Path(run["data"]) / VALIDATION_FILENAME)

    torch.manual_seed(run["seed"])
    model = TransformerLM(config)
    optimizer = AdamW(model.parameters(), learning_rate=settings.max_learning_rate, betas=settings.betas, weight_decay=settings.weight_decay)
    generator = torch.Generator().manual_seed(run["seed"])

    if arguments.resume:
        start_step = load_checkpoint(latest_checkpoint(run_dir), model, optimizer, generator)
        print(f"Retomando desde el paso {start_step}")
    else:
        start_step = 0
        save_checkpoint(checkpoint_path(run_dir, 0), model, optimizer, 0, generator)  # el «antes», para comparar
        initial_validation = estimate_validation_loss(model, validation_tokens, settings.batch_size)
        log_metrics(run_dir, {"step": 0, "val_loss": initial_validation})
        print(f"Modelo de {count_parameters(model):,} parámetros · {len(train_tokens):,} tokens de entrenamiento".replace(",", "."))
        print(f"paso     0 · validación {initial_validation:.4f}")

    tokens_per_step = settings.batch_size * config.context_length
    started_at = time.perf_counter()
    step = start_step
    while step < settings.total_steps:
        if (time.perf_counter() - started_at) / 60 >= arguments.max_minutes:
            print(f"Se acabó el tiempo ({arguments.max_minutes} min) en el paso {step}")
            break
        step_started_at = time.perf_counter()
        loss = train_one_step(model, optimizer, train_tokens, settings, step, generator)
        step += 1
        if not math.isfinite(loss):
            raise ValueError(f"La pérdida se volvió {loss} en el paso {step}; el último progreso guardado sigue intacto")
        tokens_per_second = tokens_per_step / (time.perf_counter() - step_started_at)
        record = {"step": step, "loss": round(loss, 5), "lr": optimizer.learning_rate, "tokens_per_s": round(tokens_per_second),
                  "elapsed_s": round(time.perf_counter() - started_at, 1)}
        if step % arguments.eval_every == 0:
            record["val_loss"] = round(estimate_validation_loss(model, validation_tokens, settings.batch_size), 5)
        log_metrics(run_dir, record)
        if step % arguments.log_every == 0 or "val_loss" in record:
            validation = f" · validación {record['val_loss']:.4f}" if "val_loss" in record else ""
            print(f"paso {step:5d} · pérdida {loss:.4f} · lr {optimizer.learning_rate:.2e} · {tokens_per_second:,.0f} tokens/s{validation}".replace(",", "."))
        if step % arguments.checkpoint_every == 0:
            save_checkpoint(checkpoint_path(run_dir, step), model, optimizer, step, generator)

    final_validation = estimate_validation_loss(model, validation_tokens, settings.batch_size)
    log_metrics(run_dir, {"step": step, "val_loss": round(final_validation, 5), "final": True})
    save_checkpoint(checkpoint_path(run_dir, step), model, optimizer, step, generator)
    print(f"Final: paso {step} · validación {final_validation:.4f} · guardado en {checkpoint_path(run_dir, step)}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm.train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/tinystories-valid", help="carpeta con train.npy y val.npy")
    parser.add_argument("--out", required=True, help="carpeta del entrenamiento")
    parser.add_argument("--tokenizer", default="tokenizers/tinystories-10k")
    parser.add_argument("--resume", action="store_true", help="seguir desde el último checkpoint de --out")
    parser.add_argument("--max-minutes", type=float, default=15.0)
    parser.add_argument("--steps", type=int, default=800, help="pasos totales del programa de learning rate")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    return parser


def main() -> int:
    arguments = build_argument_parser().parse_args()
    try:
        run_training(arguments)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
