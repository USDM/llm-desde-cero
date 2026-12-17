"""Guardar y cargar un tokenizador en el formato de GPT-2 (vocab.json + merges.txt).

El problema: las piezas son bytes, y muchos bytes no se pueden escribir en un fichero
de texto (el espacio, el salto de línea, o medio carácter de una «ñ»). GPT-2 lo resolvió
asignando a cada uno de los 256 bytes un carácter visible:

- los bytes que ya son caracteres visibles (letras, números, signos) se quedan igual;
- los demás se desplazan a caracteres Unicode a partir del 256. Así el espacio (byte 32)
  se escribe «Ġ» y el salto de línea (byte 10) «Ċ».

Con esa traducción cualquier pieza se puede escribir como texto y volver a leer sin
perder nada.
"""

import json
from collections.abc import Sequence
from pathlib import Path

from llm.tokenizer.bpe import NUMBER_OF_BYTE_VALUES, Merge

VOCAB_FILENAME = "vocab.json"
MERGES_FILENAME = "merges.txt"
MERGES_HEADER = "#version: 0.2"


def build_gpt2_byte_to_character() -> dict[int, str]:
    """Tabla de GPT-2: cada byte (0–255) → un carácter visible."""
    visible_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_to_character = {byte: chr(byte) for byte in visible_bytes}
    next_free_character = NUMBER_OF_BYTE_VALUES
    for byte in range(NUMBER_OF_BYTE_VALUES):
        if byte not in byte_to_character:
            byte_to_character[byte] = chr(next_free_character)
            next_free_character += 1
    return byte_to_character


BYTE_TO_CHARACTER = build_gpt2_byte_to_character()
CHARACTER_TO_BYTE = {character: byte for byte, character in BYTE_TO_CHARACTER.items()}


def piece_to_visible_text(piece: bytes) -> str:
    """b" the" → "Ġthe"."""
    return "".join(BYTE_TO_CHARACTER[byte] for byte in piece)


def visible_text_to_piece(text: str) -> bytes:
    """"Ġthe" → b" the"."""
    return bytes(CHARACTER_TO_BYTE[character] for character in text)


def save_vocab_and_merges(
    directory: Path, vocab: dict[int, bytes], merges: Sequence[Merge]
) -> None:
    """Escribe vocab.json (pieza visible → id) y merges.txt (una fusión por línea)."""
    directory.mkdir(parents=True, exist_ok=True)
    visible_vocab = {piece_to_visible_text(piece): token_id for token_id, piece in sorted(vocab.items())}
    (directory / VOCAB_FILENAME).write_text(
        json.dumps(visible_vocab, ensure_ascii=False, indent=0), encoding="utf-8"
    )
    merge_lines = [
        f"{piece_to_visible_text(left)} {piece_to_visible_text(right)}" for left, right in merges
    ]
    (directory / MERGES_FILENAME).write_text(
        "\n".join([MERGES_HEADER, *merge_lines]) + "\n", encoding="utf-8"
    )


def load_vocab_and_merges(directory: Path) -> tuple[dict[int, bytes], list[Merge]]:
    """Lee una carpeta en formato GPT-2 (la nuestra o la oficial de GPT-2)."""
    visible_vocab: dict[str, int] = json.loads(
        (directory / VOCAB_FILENAME).read_text(encoding="utf-8")
    )
    vocab = {token_id: visible_text_to_piece(text) for text, token_id in visible_vocab.items()}

    merges: list[Merge] = []
    for line in (directory / MERGES_FILENAME).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#version"):
            continue
        # Nunca hay espacios dentro de una pieza (el espacio se escribe «Ġ»), así que el
        # único espacio de la línea es el que separa izquierda y derecha.
        left_text, right_text = line.split(" ")
        merges.append((visible_text_to_piece(left_text), visible_text_to_piece(right_text)))
    return vocab, merges
