"""La fábrica del entrenamiento BPE, estación por estación.

Toma un texto de ejemplo, lo pasa por cada función de `llm.tokenizer.bpe` y enseña
qué sale de cada una. Uso:

    uv run python scripts/fabrica_entrenamiento.py
    uv run python scripts/fabrica_entrenamiento.py "tu propio texto" 8
"""

import sys
import tempfile
from collections import Counter
from pathlib import Path

from llm.tokenizer.bpe import (
    adjacent_pairs,
    build_vocab,
    count_word_frequencies,
    learn_merges,
    merge_pair_in_word,
    pick_most_frequent_pair,
    pretokenize,
    split_on_special_tokens,
    train_bpe,
)

EXAMPLE_TEXT = "the cat sat. the cat ran.<|endoftext|>the hat"
EXAMPLE_NUMBER_OF_MERGES = 6
SPECIAL_TOKENS = ["<|endoftext|>"]


def show_piece(piece: bytes) -> str:
    """b" th" → "␣th": el espacio se ve como ␣ para no perderlo de vista."""
    return piece.decode("utf-8", errors="replace").replace(" ", "␣")


def show_word(word: tuple[bytes, ...]) -> str:
    return " ".join(show_piece(piece) for piece in word)


def print_station(number: int, function_name: str, description: str) -> None:
    print(f"\n━━ Estación {number} · {function_name} ━━")
    print(f"   {description}\n")


def run_factory(text: str, number_of_merges: int) -> None:
    print(f"ENTRADA: {text!r}")

    print_station(1, "split_on_special_tokens", "aparta las marcas de fin de cuento")
    chunks = split_on_special_tokens(text, SPECIAL_TOKENS)
    for chunk in chunks:
        print(f"   {chunk!r}")

    print_station(2, "pretokenize", "corta cada trozo en palabras (las marcas se saltan)")
    for chunk in chunks:
        if chunk in SPECIAL_TOKENS:
            print(f"   {chunk!r:22} → (marca: no se corta ni se cuenta)")
        else:
            print(f"   {chunk!r:22} → {[show_piece(p.encode()) for p in pretokenize(chunk)]}")

    print_station(3, "count_word_frequencies (+ split_into_bytes)",
                  "cuenta cada palabra distinta y la parte en bytes")
    word_frequencies = count_word_frequencies(text, SPECIAL_TOKENS)
    for word, frequency in sorted(word_frequencies.items(), key=lambda item: -item[1]):
        print(f"   {show_word(word):16} × {frequency}")

    print_station(4, "adjacent_pairs → pick_most_frequent_pair → merge_pair_in_word",
                  "ronda a ronda: contar parejas, elegir la ganadora, fusionarla")
    words = dict(word_frequencies)
    merges_round_by_round = []
    for round_number in range(1, number_of_merges + 1):
        pair_counts: Counter = Counter()
        for word, frequency in words.items():
            for pair in adjacent_pairs(word):
                pair_counts[pair] += frequency
        if not pair_counts:
            print("   No quedan parejas: todas las palabras son una sola pieza.")
            break
        best_pair = pick_most_frequent_pair(pair_counts)
        merges_round_by_round.append(best_pair)
        ranking = sorted(pair_counts.items(), key=lambda item: (item[1], item[0]), reverse=True)[:4]
        print(f"   Ronda {round_number}")
        print("     parejas más frecuentes: " + ", ".join(
            f"({show_piece(left)},{show_piece(right)})={count}" for (left, right), count in ranking))
        left, right = best_pair
        print(f"     gana: {show_piece(left)} + {show_piece(right)} → «{show_piece(left + right)}»")
        words = {merge_pair_in_word(word, best_pair): frequency for word, frequency in words.items()}
        print("     palabras ahora: " + " | ".join(show_word(word) for word in words))

    print_station(5, "learn_merges (versión rápida)",
                  "hace todo lo de la estación 4 de golpe, revisando solo lo que cambia")
    fast_merges = learn_merges(word_frequencies, number_of_merges)
    print("   " + ", ".join(f"{show_piece(left)}+{show_piece(right)}" for left, right in fast_merges))
    print(f"   ¿Igual que ronda a ronda? {'sí' if fast_merges == merges_round_by_round else 'NO'}")

    print_station(6, "build_vocab", "numera las piezas: bytes, marcas y fusiones")
    vocab = build_vocab(SPECIAL_TOKENS, fast_merges)
    print(f"   0–255  → los 256 bytes (p. ej. 116 = {show_piece(vocab[116])!r}, 32 = {show_piece(vocab[32])!r})")
    for token_id in range(256, len(vocab)):
        print(f"   {token_id:<6} → {show_piece(vocab[token_id])!r}")

    print_station(7, "train_bpe", "la función que usarás: todo lo anterior a partir de un fichero")
    with tempfile.TemporaryDirectory() as folder:
        input_path = Path(folder) / "entrada.txt"
        input_path.write_text(text, encoding="utf-8")
        vocab_size = 256 + len(SPECIAL_TOKENS) + number_of_merges
        trained_vocab, trained_merges = train_bpe(input_path, vocab_size, SPECIAL_TOKENS)
    print(f"   train_bpe(entrada.txt, vocab_size={vocab_size})")
    print(f"   → {len(trained_vocab)} piezas · fusiones: "
          + ", ".join(f"{show_piece(left)}+{show_piece(right)}" for left, right in trained_merges))
    print(f"\nPRODUCTO: un vocabulario de {len(trained_vocab)} piezas; las nuevas son "
          + ", ".join(repr(show_piece(trained_vocab[i])) for i in range(257, len(trained_vocab))))


if __name__ == "__main__":
    custom_text = sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_TEXT
    custom_merges = int(sys.argv[2]) if len(sys.argv) > 2 else EXAMPLE_NUMBER_OF_MERGES
    run_factory(custom_text, custom_merges)
