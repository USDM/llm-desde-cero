"""Entrenamiento BPE: aprender qué pares de bytes fusionar.

Pendiente de implementar en TK-tokenizador-bpe-2. Aquí solo están las firmas,
para que los tests puedan escribirse antes que el código.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

# Un «byte» suelto o una pieza ya fusionada, siempre como bytes: b"t", b"he", b" the".
Piece = bytes
# Una fusión aprendida: el par (izquierda, derecha) que pasa a ser una sola pieza.
Merge = tuple[Piece, Piece]
# Una palabra partida en piezas, p. ej. (b" ", b"t", b"he").
Word = tuple[Piece, ...]

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<|endoftext|>",)

# Expresión regular de GPT-2 para el primer corte del texto en «palabras».
# Necesita el paquete `regex` (no `re`) por las categorías Unicode \p{L} y \p{N}.
GPT2_PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def split_on_special_tokens(text: str, special_tokens: Sequence[str]) -> list[str]:
    """Parte el texto dejando cada token especial como un trozo propio.

    Si un especial contiene a otro, gana el más largo.
    """
    raise NotImplementedError("TK-tokenizador-bpe-2")


def pretokenize(text: str) -> list[str]:
    """Corta un texto (sin tokens especiales) con la expresión regular de GPT-2."""
    raise NotImplementedError("TK-tokenizador-bpe-2")


def count_word_frequencies(text: str, special_tokens: Sequence[str]) -> dict[Word, int]:
    """Cuenta cuántas veces aparece cada palabra, ya partida en bytes sueltos.

    Los tokens especiales separan el texto y no se cuentan como palabras.
    """
    raise NotImplementedError("TK-tokenizador-bpe-2")


def learn_merges(word_frequencies: dict[Word, int], number_of_merges: int) -> list[Merge]:
    """Versión incremental: solo recalcula los pares de las palabras afectadas."""
    raise NotImplementedError("TK-tokenizador-bpe-2")


def learn_merges_naive(word_frequencies: dict[Word, int], number_of_merges: int) -> list[Merge]:
    """Versión de libro: recuenta todos los pares en cada ronda. Lenta, pero obvia."""
    raise NotImplementedError("TK-tokenizador-bpe-2")


def build_vocab(special_tokens: Iterable[str], merges: Sequence[Merge]) -> dict[int, bytes]:
    """Ids 0–255 = bytes; luego los especiales; luego una entrada por fusión."""
    raise NotImplementedError("TK-tokenizador-bpe-2")


def train_bpe(
    input_path: str | Path,
    vocab_size: int,
    special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
) -> tuple[dict[int, bytes], list[Merge]]:
    """Entrena un tokenizador BPE con el texto de `input_path`.

    Devuelve el vocabulario (id → bytes) y la lista de fusiones en orden.
    """
    raise NotImplementedError("TK-tokenizador-bpe-2")
