"""Entrenamiento BPE: aprender qué pares de bytes fusionar.

La idea completa en cuatro pasos:

1. Cortar el texto en «palabras» (pre-tokenizar) con la regla de GPT-2.
2. Contar cuántas veces aparece cada palabra distinta. Así no recorremos el texto
   entero en cada ronda: « the» puede salir 200.000 veces, pero se guarda una sola vez
   con su frecuencia.
3. Partir cada palabra en bytes sueltos y, ronda tras ronda, fusionar el par de piezas
   vecinas más frecuente.
4. El vocabulario final son los 256 bytes, los tokens especiales y una pieza nueva por
   cada fusión.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import regex

# Una pieza: un byte suelto o varios ya fusionados, siempre como bytes: b"t", b" the".
Piece = bytes
# Una fusión aprendida: el par (izquierda, derecha) que pasa a ser una sola pieza.
Merge = tuple[Piece, Piece]
# Una palabra partida en piezas, p. ej. (b" ", b"t", b"he").
Word = tuple[Piece, ...]
# Se llama con (fusiones hechas, fusiones pedidas) para enseñar el avance.
ProgressCallback = Callable[[int, int], None]

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<|endoftext|>",)

NUMBER_OF_BYTE_VALUES = 256

# Expresión regular de GPT-2 para el primer corte del texto en «palabras».
# Necesita el paquete `regex` (no `re`) por las categorías Unicode \p{L} y \p{N}.
# Por partes:
#   '(?:[sdmt]|ll|ve|re)   contracciones inglesas: 's 't 'll 've 're ...
#    ?\p{L}+               letras, con el espacio de delante pegado (« world»)
#    ?\p{N}+               números, igual
#    ?[^\s\p{L}\p{N}]+     puntuación y símbolos, igual
#   \s+(?!\S)              espacios sobrantes, salvo el último, que se pega a la palabra siguiente
#   \s+                    cualquier otro espacio
GPT2_PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
_GPT2_PRETOKENIZE_REGEX = regex.compile(GPT2_PRETOKENIZE_PATTERN)


# ---------------------------------------------------------------------------
# 1. Cortar el texto
# ---------------------------------------------------------------------------


def split_on_special_tokens(text: str, special_tokens: Sequence[str]) -> list[str]:
    """Parte el texto dejando cada token especial como un trozo propio.

    "hola<|endoftext|>adiós" → ["hola", "<|endoftext|>", "adiós"]

    Si un especial contiene a otro, gana el más largo: por eso se ordenan de mayor a
    menor longitud antes de construir la expresión (la alternancia prueba en orden).
    """
    if not special_tokens:
        return [text] if text else []
    longest_first = sorted(special_tokens, key=len, reverse=True)
    # Los paréntesis hacen que `split` conserve los especiales en el resultado.
    pattern = "(" + "|".join(regex.escape(token) for token in longest_first) + ")"
    return [chunk for chunk in regex.split(pattern, text) if chunk]


def pretokenize(text: str) -> list[str]:
    """Corta un texto (sin tokens especiales) con la expresión regular de GPT-2.

    "Hello, world!" → ["Hello", ",", " world", "!"]
    """
    return _GPT2_PRETOKENIZE_REGEX.findall(text)


def split_into_bytes(text: str) -> Word:
    """" the" → (b" ", b"t", b"h", b"e"): el punto de partida de toda palabra."""
    return tuple(bytes([byte]) for byte in text.encode("utf-8"))


def count_word_frequencies(text: str, special_tokens: Sequence[str]) -> dict[Word, int]:
    """Cuenta cuántas veces aparece cada palabra, ya partida en bytes sueltos.

    Los tokens especiales separan el texto y no se cuentan como palabras: así nunca
    entran en una fusión.
    """
    special_token_set = set(special_tokens)
    pretoken_counts: Counter[str] = Counter()
    for chunk in split_on_special_tokens(text, special_tokens):
        if chunk in special_token_set:
            continue
        pretoken_counts.update(pretokenize(chunk))
    return {split_into_bytes(pretoken): count for pretoken, count in pretoken_counts.items()}


# ---------------------------------------------------------------------------
# 2. Aprender las fusiones
# ---------------------------------------------------------------------------


def merge_pair_in_word(word: Word, pair: Merge) -> Word:
    """Sustituye cada aparición del par por su fusión, de izquierda a derecha.

    (b"n", b"e", b"w", b"e", b"s", b"t") con (b"s", b"t") → (b"n", b"e", b"w", b"e", b"st")
    """
    left, right = pair
    merged_pieces: list[Piece] = []
    position = 0
    while position < len(word):
        is_pair_here = (
            position + 1 < len(word) and word[position] == left and word[position + 1] == right
        )
        if is_pair_here:
            merged_pieces.append(left + right)
            position += 2
        else:
            merged_pieces.append(word[position])
            position += 1
    return tuple(merged_pieces)


def adjacent_pairs(word: Word) -> list[Merge]:
    """(b"l", b"o", b"w") → [(b"l", b"o"), (b"o", b"w")]."""
    return list(zip(word, word[1:]))


def pick_most_frequent_pair(pair_counts: dict[Merge, int]) -> Merge:
    """El par más frecuente; si empatan, el mayor comparando bytes (regla R5).

    Comparar tuplas (frecuencia, par) hace las dos cosas a la vez: primero manda la
    frecuencia y, a igual frecuencia, el par. (b"s", b"t") > (b"e", b"s") porque s > e.
    """
    return max(pair_counts, key=lambda pair: (pair_counts[pair], pair))


def learn_merges_naive(word_frequencies: dict[Word, int], number_of_merges: int) -> list[Merge]:
    """Versión de libro: en cada ronda recuenta todos los pares de todas las palabras.

    Fácil de leer y de comprobar a mano, pero lenta: con 10.000 rondas recorre todas
    las palabras 10.000 veces. Sirve de referencia para la versión incremental.
    """
    words = dict(word_frequencies)
    merges: list[Merge] = []
    for _ in range(number_of_merges):
        pair_counts: Counter[Merge] = Counter()
        for word, frequency in words.items():
            for pair in adjacent_pairs(word):
                pair_counts[pair] += frequency
        if not pair_counts:
            break  # todas las palabras son ya una sola pieza: no queda nada que fusionar
        best_pair = pick_most_frequent_pair(pair_counts)
        merges.append(best_pair)
        words = {merge_pair_in_word(word, best_pair): frequency for word, frequency in words.items()}
    return merges


def learn_merges(
    word_frequencies: dict[Word, int],
    number_of_merges: int,
    on_progress: ProgressCallback | None = None,
) -> list[Merge]:
    """Versión incremental: mismas fusiones que la de libro, pero mucho más rápida.

    La observación clave: al fusionar un par, solo cambian las palabras que lo
    contienen. Las demás conservan sus pares y sus cuentas. Así que guardamos:

    - `pair_counts`: cuántas veces aparece cada par en todo el texto.
    - `words_containing_pair`: para cada par, en qué palabras está.

    En cada ronda solo se tocan las palabras afectadas: se restan sus pares viejos y
    se suman los nuevos.
    """
    words: list[Word] = list(word_frequencies)
    frequencies: list[int] = [word_frequencies[word] for word in words]

    pair_counts: Counter[Merge] = Counter()
    words_containing_pair: defaultdict[Merge, set[int]] = defaultdict(set)
    for word_index, word in enumerate(words):
        for pair in adjacent_pairs(word):
            pair_counts[pair] += frequencies[word_index]
            words_containing_pair[pair].add(word_index)

    merges: list[Merge] = []
    for _ in range(number_of_merges):
        if not pair_counts:
            break
        best_pair = pick_most_frequent_pair(pair_counts)
        merges.append(best_pair)
        if on_progress is not None:
            on_progress(len(merges), number_of_merges)

        # `list(...)` porque el conjunto cambia mientras actualizamos.
        for word_index in list(words_containing_pair[best_pair]):
            old_word = words[word_index]
            new_word = merge_pair_in_word(old_word, best_pair)
            frequency = frequencies[word_index]

            for pair in adjacent_pairs(old_word):
                pair_counts[pair] -= frequency
                if pair_counts[pair] == 0:
                    del pair_counts[pair]  # que no lo vuelva a elegir ni ocupe sitio
                words_containing_pair[pair].discard(word_index)
            for pair in adjacent_pairs(new_word):
                pair_counts[pair] += frequency
                words_containing_pair[pair].add(word_index)

            words[word_index] = new_word
    return merges


# ---------------------------------------------------------------------------
# 3. Juntarlo todo
# ---------------------------------------------------------------------------


def build_vocab(special_tokens: Iterable[str], merges: Sequence[Merge]) -> dict[int, bytes]:
    """Ids 0–255 = bytes; luego los especiales; luego una entrada por fusión (regla R1)."""
    vocab: dict[int, bytes] = {byte: bytes([byte]) for byte in range(NUMBER_OF_BYTE_VALUES)}
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")
    for left, right in merges:
        vocab[len(vocab)] = left + right
    return vocab


def read_training_text(input_path: Path) -> str:
    """Lee el fichero entero como UTF-8, con errores que dicen qué fichero falló."""
    if not input_path.is_file():
        raise FileNotFoundError(f"No existe el fichero de entrada: {input_path}")
    try:
        return input_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{input_path} no es texto UTF-8 válido ({error.reason})") from error


def train_bpe(
    input_path: str | Path,
    vocab_size: int,
    special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict[int, bytes], list[Merge]]:
    """Entrena un tokenizador BPE con el texto de `input_path`.

    Devuelve el vocabulario (id → bytes) y la lista de fusiones en orden.
    `vocab_size` cuenta todo: 256 bytes + especiales + fusiones (regla R2).
    """
    minimum_vocab_size = NUMBER_OF_BYTE_VALUES + len(special_tokens)
    if vocab_size < minimum_vocab_size:
        raise ValueError(
            f"vocab_size={vocab_size} es demasiado pequeño: hacen falta al menos "
            f"{minimum_vocab_size} (256 bytes + {len(special_tokens)} tokens especiales)"
        )

    text = read_training_text(Path(input_path))
    word_frequencies = count_word_frequencies(text, special_tokens)
    merges = learn_merges(word_frequencies, vocab_size - minimum_vocab_size, on_progress)
    return build_vocab(special_tokens, merges), merges
