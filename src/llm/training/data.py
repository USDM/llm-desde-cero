"""Preparar los tokens y sacar lotes. Pendiente de TK-transformer-6."""

from pathlib import Path

import numpy as np
import torch

TRAIN_FILENAME = "train.npy"
VALIDATION_FILENAME = "val.npy"


def prepare_token_files(
    tokenizer_dir: str | Path, input_path: str | Path, output_dir: str | Path, validation_fraction: float = 0.05
) -> tuple[int, int]:
    """Codifica el texto, lo parte por cuentos (95/5) y guarda train.npy y val.npy en uint16.

    Devuelve (tokens de entrenamiento, tokens de validación).
    """
    raise NotImplementedError("TK-transformer-6")


def load_tokens(path: str | Path) -> np.ndarray:
    """Abre un .npy de tokens sin cargarlo entero en memoria (memmap)."""
    raise NotImplementedError("TK-transformer-6")


def get_batch(
    tokens: np.ndarray, batch_size: int, context_length: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trozos al azar: entradas (lote, posiciones) y objetivos = las mismas desplazadas una posición."""
    raise NotImplementedError("TK-transformer-6")
