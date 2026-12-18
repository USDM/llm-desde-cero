"""Preparar los tokens y sacar lotes.

Preparar se hace una vez: el texto se convierte en números, se parte en entrenamiento y
validación por cuentos completos y se guarda en disco. Entrenar lee de ahí lotes al azar.
"""

from pathlib import Path

import numpy as np
import torch

from llm.tokenizer import Tokenizer
from llm.tokenizer.bpe import read_training_text

TRAIN_FILENAME = "train.npy"
VALIDATION_FILENAME = "val.npy"
END_OF_TEXT = "<|endoftext|>"
LARGEST_UINT16 = 65535


def split_into_stories(text: str) -> list[str]:
    """Corta el texto después de cada <|endoftext|>, conservando la marca en su cuento.

    "A<|endoftext|>B<|endoftext|>\\n" → ["A<|endoftext|>", "B<|endoftext|>", "\\n"]
    """
    pieces = text.split(END_OF_TEXT)
    stories = [piece + END_OF_TEXT for piece in pieces[:-1]]
    if pieces[-1]:
        stories.append(pieces[-1])  # lo que queda tras la última marca (p. ej. un salto de línea)
    return stories


def prepare_token_files(
    tokenizer_dir: str | Path, input_path: str | Path, output_dir: str | Path, validation_fraction: float = 0.05
) -> tuple[int, int]:
    """Codifica el texto, lo parte por cuentos (95/5) y guarda train.npy y val.npy en uint16.

    Devuelve (tokens de entrenamiento, tokens de validación).
    """
    tokenizer_dir = Path(tokenizer_dir)
    if not (tokenizer_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"No hay un tokenizador en {tokenizer_dir} (falta vocab.json)")
    tokenizer = Tokenizer.from_dir(tokenizer_dir)
    if len(tokenizer.vocab) > LARGEST_UINT16 + 1:
        raise ValueError(f"El vocabulario ({len(tokenizer.vocab)}) no cabe en 2 bytes por token")

    stories = split_into_stories(read_training_text(Path(input_path)))
    validation_stories = max(1, round(len(stories) * validation_fraction))
    # Los últimos cuentos van a validación: así ninguno queda partido entre los dos trozos.
    train_text = "".join(stories[:-validation_stories])
    validation_text = "".join(stories[-validation_stories:])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = []
    for text, filename in ((train_text, TRAIN_FILENAME), (validation_text, VALIDATION_FILENAME)):
        token_ids = np.array(tokenizer.encode(text), dtype=np.uint16)
        np.save(output_dir / filename, token_ids)
        counts.append(len(token_ids))
    return counts[0], counts[1]


def load_tokens(path: str | Path) -> np.ndarray:
    """Abre un .npy de tokens sin cargarlo entero en memoria (memmap)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el fichero de tokens: {path}")
    return np.load(path, mmap_mode="r")


def get_batch(
    tokens: np.ndarray, batch_size: int, context_length: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trozos al azar: entradas (lote, posiciones) y objetivos = las mismas desplazadas una posición."""
    if len(tokens) <= context_length:
        raise ValueError(f"Hay {len(tokens)} tokens y hacen falta más de {context_length} para sacar un lote")
    # Dónde empieza cada trozo; el generador propio hace que retomar dé los mismos lotes.
    starts = torch.randint(0, len(tokens) - context_length, (batch_size,), generator=generator).numpy()
    window = starts[:, None] + np.arange(context_length + 1)  # (lote, posiciones + 1)
    chunks = torch.from_numpy(tokens[window].astype(np.int64))
    return chunks[:, :-1], chunks[:, 1:]  # el objetivo de cada posición es el token siguiente
