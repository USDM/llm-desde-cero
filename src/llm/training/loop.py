"""Un paso de entrenamiento y sus ajustes. Pendiente de TK-transformer-6."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from llm.training.optimizer import AdamW


@dataclass(frozen=True)
class TrainingSettings:
    batch_size: int = 32
    max_learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    warmup_steps: int = 100
    total_steps: int = 800
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0


def train_one_step(
    model: nn.Module,
    optimizer: AdamW,
    train_tokens: np.ndarray,
    settings: TrainingSettings,
    step: int,
    generator: torch.Generator,
) -> float:
    """Ajusta el LR del paso, saca un lote, calcula la pérdida, retropropaga, recorta y corrige.

    Devuelve la pérdida del lote.
    """
    raise NotImplementedError("TK-transformer-6")
