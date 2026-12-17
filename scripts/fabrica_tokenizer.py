"""La fábrica de codificar y decodificar, estación por estación.

Toma una frase, la pasa por cada función de `Tokenizer` y enseña qué sale de cada una,
hasta los números; luego hace el camino de vuelta. Uso:

    uv run python scripts/fabrica_tokenizer.py
    uv run python scripts/fabrica_tokenizer.py "tu propia frase"

Necesita un tokenizador entrenado en tokenizers/tinystories-10k:

    uv run python -m llm.tokenizer train --input data/TinyStoriesV2-GPT4-valid.txt \\
        --vocab-size 10000 --out tokenizers/tinystories-10k
"""

import sys
from pathlib import Path

from llm.tokenizer import Tokenizer
from llm.tokenizer.bpe import adjacent_pairs, merge_pair_in_word, pretokenize, split_into_bytes, split_on_special_tokens
from llm.tokenizer.gpt2_format import piece_to_visible_text

TOKENIZER_DIR = Path("tokenizers/tinystories-10k")
EXAMPLE_TEXT = "The cat sat.<|endoftext|>Lily smiled!"


def show_piece(piece: bytes) -> str:
    """Como en vocab.json: el espacio es «Ġ»."""
    return piece_to_visible_text(piece)


def show_word(word) -> str:
    return " ".join(show_piece(piece) for piece in word)


def print_station(number: str, function_name: str, description: str) -> None:
    print(f"\n━━ Estación {number} · {function_name} ━━")
    print(f"   {description}\n")


def run_factory(text: str) -> None:
    if not (TOKENIZER_DIR / "vocab.json").exists():
        sys.exit(f"Falta {TOKENIZER_DIR}: entrena primero (ver el docstring de este script).")

    print_station("0", "Tokenizer.from_dir", "carga vocab.json y merges.txt")
    tokenizer = Tokenizer.from_dir(TOKENIZER_DIR)
    print(f"   {len(tokenizer.vocab)} piezas · {len(tokenizer.merges)} fusiones con su rango "
          f"(0 = {show_piece(tokenizer.merges[0][0])}+{show_piece(tokenizer.merges[0][1])}, "
          f"1 = {show_piece(tokenizer.merges[1][0])}+{show_piece(tokenizer.merges[1][1])}, …)")

    print(f"\nENTRADA: {text!r}")

    print_station("1", "split_on_special_tokens", "aparta las marcas de fin de cuento")
    chunks = split_on_special_tokens(text, tokenizer.special_tokens)
    for chunk in chunks:
        print(f"   {chunk!r}")

    print_station("2", "pretokenize", "corta cada trozo en palabras")
    pretokens_in_order = []
    for chunk in chunks:
        if chunk in tokenizer.special_token_set:
            print(f"   {chunk!r:16} → marca: va directa a su id, sin fusiones")
            pretokens_in_order.append(chunk)
        else:
            pieces = pretokenize(chunk)
            print(f"   {chunk!r:16} → {[p.replace(' ', 'Ġ') for p in pieces]}")
            pretokens_in_order.extend(pieces)

    print_station("3", "split_into_bytes → apply_merges",
                  "cada palabra: a bytes, y fusionar la pareja de rango más bajo hasta que no quede ninguna")
    for pretoken in pretokens_in_order:
        if pretoken in tokenizer.special_token_set:
            continue
        word = split_into_bytes(pretoken)
        print(f"   «{pretoken.replace(' ', 'Ġ')}»   empieza: {show_word(word)}")
        while len(word) > 1:
            known_pairs = [pair for pair in adjacent_pairs(word) if pair in tokenizer.merge_rank]
            if not known_pairs:
                break
            earliest = min(known_pairs, key=tokenizer.merge_rank.__getitem__)
            candidates = ", ".join(
                f"{show_piece(left)}+{show_piece(right)}#{tokenizer.merge_rank[(left, right)]}"
                for left, right in sorted(known_pairs, key=tokenizer.merge_rank.__getitem__))
            word = merge_pair_in_word(word, earliest)
            print(f"      candidatas [{candidates}] → aplica #{tokenizer.merge_rank[earliest]}: {show_word(word)}")
        assert word == tokenizer.apply_merges(split_into_bytes(pretoken))
        print(f"      final: {show_word(word)}\n")

    print_station("4", "id_by_piece (dentro de encode)", "cada pieza final → su número")
    token_ids = tokenizer.encode(text)
    for token_id in token_ids:
        print(f"   {show_piece(tokenizer.vocab[token_id]):16} → {token_id}")

    print(f"\nPRODUCTO de encode: {token_ids}")

    print_station("5", "decode", "el camino de vuelta: números → bytes → texto")
    all_bytes = b"".join(tokenizer.vocab[token_id] for token_id in token_ids)
    print(f"   bytes pegados: {all_bytes!r}")
    decoded = tokenizer.decode(token_ids)
    print(f"   texto:         {decoded!r}")
    print(f"   ¿idéntico a la entrada? {'sí' if decoded == text else 'NO'}")


if __name__ == "__main__":
    run_factory(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_TEXT)
