"""Comando `python -m llm.data prepare`: convertir los cuentos en números una sola vez.

    uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \\
        --input data/TinyStoriesV2-GPT4-valid.txt --out data/tinystories-valid

    # Fase 3: TODO el fichero de entrenamiento, con la validación de siempre, en paralelo
    uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \
        --input data/TinyStoriesV2-GPT4-train.txt --out data/tinystories-full \
        --validation-from data/tinystories-valid/val.npy --workers 4
"""

import argparse
import os
import sys
import time

from llm.training.data import prepare_token_files


def run_prepare(arguments: argparse.Namespace) -> None:
    started_at = time.perf_counter()
    train_count, validation_count = prepare_token_files(
        arguments.tokenizer, arguments.input, arguments.out, arguments.validation_fraction,
        workers=arguments.workers, validation_from=arguments.validation_from,
    )
    elapsed_seconds = time.perf_counter() - started_at
    print(f"Entrenamiento: {train_count:,} tokens · validación: {validation_count:,} tokens".replace(",", "."))
    print(f"Guardado en {arguments.out} ({elapsed_seconds:.1f} s)")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm.data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="codifica el texto y lo parte en train.npy y val.npy")
    prepare.add_argument("--tokenizer", required=True, help="carpeta con vocab.json y merges.txt")
    prepare.add_argument("--input", required=True, help="fichero de texto UTF-8")
    prepare.add_argument("--out", required=True, help="carpeta donde guardar train.npy y val.npy")
    prepare.add_argument("--validation-fraction", type=float, default=0.05, help="fracción de cuentos para validación")
    prepare.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="procesos en paralelo (por defecto, todos los núcleos)")
    prepare.add_argument("--validation-from", default=None, help="usar este val.npy como validación y todo --input para entrenar")
    prepare.set_defaults(run=run_prepare)
    return parser


def main() -> int:
    arguments = build_argument_parser().parse_args()
    try:
        arguments.run(arguments)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
