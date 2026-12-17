"""Comandos del tokenizador.

    uv run python -m llm.tokenizer train  --input data/TinyStoriesV2-GPT4-valid.txt \\
                                          --vocab-size 10000 --out tokenizers/tinystories-10k
    uv run python -m llm.tokenizer encode --tokenizer tokenizers/tinystories-10k "Once upon a time"
    uv run python -m llm.tokenizer decode --tokenizer tokenizers/tinystories-10k 7454 1124 258 551
"""

import argparse
import sys
import time

from llm.tokenizer.bpe import DEFAULT_SPECIAL_TOKENS, train_bpe
from llm.tokenizer.gpt2_format import piece_to_visible_text
from llm.tokenizer.tokenizer import Tokenizer

PROGRESS_EVERY_N_MERGES = 1000


def print_training_progress(merges_done: int, merges_requested: int) -> None:
    if merges_done % PROGRESS_EVERY_N_MERGES == 0 or merges_done == merges_requested:
        print(f"  fusiones: {merges_done}/{merges_requested}", file=sys.stderr)


def run_train(arguments: argparse.Namespace) -> None:
    started_at = time.perf_counter()
    vocab, merges = train_bpe(
        arguments.input, arguments.vocab_size, DEFAULT_SPECIAL_TOKENS, print_training_progress
    )
    Tokenizer(vocab, merges).save(arguments.out)
    elapsed_seconds = time.perf_counter() - started_at
    print(f"Vocabulario de {len(vocab)} piezas guardado en {arguments.out} ({elapsed_seconds:.1f} s)")


def run_encode(arguments: argparse.Namespace) -> None:
    tokenizer = Tokenizer.from_dir(arguments.tokenizer)
    token_ids = tokenizer.encode(arguments.text)
    # Línea 1: los ids (lo que verá el modelo). Línea 2: cada pieza, para ver dónde cortó.
    print(" ".join(str(token_id) for token_id in token_ids))
    print(" | ".join(piece_to_visible_text(tokenizer.vocab[token_id]) for token_id in token_ids))


def run_decode(arguments: argparse.Namespace) -> None:
    tokenizer = Tokenizer.from_dir(arguments.tokenizer)
    print(tokenizer.decode(arguments.token_ids))


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm.tokenizer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="entrena un tokenizador BPE")
    train.add_argument("--input", required=True, help="fichero de texto UTF-8")
    train.add_argument("--vocab-size", required=True, type=int, help="tamaño total del vocabulario")
    train.add_argument("--out", required=True, help="carpeta donde guardar vocab.json y merges.txt")
    train.set_defaults(run=run_train)

    encode = commands.add_parser("encode", help="texto → números")
    encode.add_argument("--tokenizer", required=True, help="carpeta con vocab.json y merges.txt")
    encode.add_argument("text", help="el texto a codificar")
    encode.set_defaults(run=run_encode)

    decode = commands.add_parser("decode", help="números → texto")
    decode.add_argument("--tokenizer", required=True, help="carpeta con vocab.json y merges.txt")
    decode.add_argument("token_ids", nargs="+", type=int, help="los ids separados por espacios")
    decode.set_defaults(run=run_decode)
    return parser


def main() -> int:
    arguments = build_argument_parser().parse_args()
    try:
        arguments.run(arguments)
    except (ValueError, FileNotFoundError) as error:
        # Errores esperables (tamaño pequeño, fichero que no existe…): mensaje claro, sin traza.
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
