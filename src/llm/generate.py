"""Comando `python -m llm.generate`: el modelo continúa un texto.

    uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time"
    uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --step 0     # sin entrenar
    uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 0
    uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --timing --no-cache   # comparar velocidad
    uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 1.2 --top-p 0.9
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from llm.device import pick_device
from llm.model.generation import generate
from llm.model.transformer import ModelConfig, TransformerLM
from llm.tokenizer import Tokenizer
from llm.training.checkpoint import read_checkpoint

END_OF_TEXT = "<|endoftext|>"


def find_checkpoint(run_dir: Path, step: int | None) -> Path:
    if step is not None:
        path = run_dir / f"step_{step:06d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"No existe {path}")
        return path
    checkpoints = sorted(run_dir.glob("step_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No hay checkpoints en {run_dir}: entrena primero con `python -m llm.train`")
    return checkpoints[-1]


def load_trained_model(run_dir: Path, step: int | None, device: torch.device | str = "cpu") -> tuple[TransformerLM, Tokenizer, int]:
    """El modelo del checkpoint pedido (con su tamaño, de run.json/checkpoint), ya en `device`."""
    run_file = run_dir / "run.json"
    if not run_file.is_file():
        raise FileNotFoundError(f"No existe {run_file}: ¿es la carpeta de un entrenamiento?")
    run = json.loads(run_file.read_text(encoding="utf-8"))
    checkpoint = read_checkpoint(find_checkpoint(run_dir, step))
    model = TransformerLM(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device), Tokenizer.from_dir(run["tokenizer"]), checkpoint["step"]


def run_generate(arguments: argparse.Namespace) -> None:
    model, tokenizer, step = load_trained_model(Path(arguments.run), arguments.step, pick_device(arguments.device))
    generator = torch.Generator().manual_seed(arguments.seed)
    end_of_text_id = tokenizer.id_by_piece[END_OF_TEXT.encode("utf-8")]
    started_at = time.perf_counter()
    new_tokens = generate(model, tokenizer.encode(arguments.prompt), arguments.max_tokens, arguments.temperature, end_of_text_id,
                          generator, top_k=arguments.top_k, top_p=arguments.top_p, use_cache=not arguments.no_cache)
    elapsed_seconds = time.perf_counter() - started_at
    filters = "".join(f" · {name} {value}" for name, value in (("top-k", arguments.top_k), ("top-p", arguments.top_p)) if value is not None)
    print(f"[modelo del paso {step} · temperatura {arguments.temperature}{filters} · {'sin' if arguments.no_cache else 'con'} caché]", file=sys.stderr)
    if arguments.timing:
        print(f"[{len(new_tokens)} tokens en {elapsed_seconds:.2f} s = {len(new_tokens) / elapsed_seconds:.0f} tokens/s]", file=sys.stderr)
    print(arguments.prompt + tokenizer.decode(new_tokens))


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm.generate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="carpeta del entrenamiento (con run.json y step_*.pt)")
    parser.add_argument("--prompt", required=True, help="el comienzo del texto")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--step", type=int, default=None, help="qué checkpoint usar (por defecto, el último; 0 = sin entrenar)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=None, help="elegir solo entre las k palabras más probables")
    parser.add_argument("--top-p", type=float, default=None, help="elegir solo entre las más probables hasta sumar p (0-1)")
    parser.add_argument("--no-cache", action="store_true", help="recalcular todo el texto en cada palabra (para comparar)")
    parser.add_argument("--timing", action="store_true", help="mostrar cuántos tokens por segundo")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="auto = la GPU si hay")
    return parser


def main() -> int:
    arguments = build_argument_parser().parse_args()
    try:
        run_generate(arguments)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
