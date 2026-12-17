"""Guardar y retomar un entrenamiento. Pendiente de TK-transformer-6."""

from pathlib import Path

import torch
from torch import nn

from llm.training.optimizer import AdamW


def save_checkpoint(
    path: str | Path, model: nn.Module, optimizer: AdamW, step: int, generator: torch.Generator
) -> None:
    raise NotImplementedError("TK-transformer-6")


def load_checkpoint(path: str | Path, model: nn.Module, optimizer: AdamW, generator: torch.Generator) -> int:
    """Restaura pesos, optimizador y generador. Devuelve el paso guardado."""
    raise NotImplementedError("TK-transformer-6")
