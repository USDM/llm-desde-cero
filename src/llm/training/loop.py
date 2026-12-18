"""Un paso de entrenamiento, sus ajustes y la medida con cuentos no vistos."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from llm.training.data import get_batch
from llm.training.loss import cross_entropy
from llm.training.optimizer import AdamW, clip_gradient_norm, cosine_learning_rate

VALIDATION_SEED = 1234  # siempre los mismos lotes de validación: así las medidas se pueden comparar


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
    optimizer.learning_rate = cosine_learning_rate(
        step, settings.max_learning_rate, settings.min_learning_rate, settings.warmup_steps, settings.total_steps
    )
    inputs, targets = get_batch(train_tokens, settings.batch_size, model.context_length, generator)
    optimizer.zero_grad()
    loss = cross_entropy(model(inputs), targets)
    loss.backward()
    clip_gradient_norm(model.parameters(), settings.grad_clip)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def estimate_validation_loss(model: nn.Module, validation_tokens: np.ndarray, batch_size: int, number_of_batches: int = 8) -> float:
    """Pérdida media en lotes de cuentos que el modelo nunca usa para aprender."""
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    losses = []
    for _ in range(number_of_batches):
        inputs, targets = get_batch(validation_tokens, batch_size, model.context_length, generator)
        losses.append(cross_entropy(model(inputs), targets).item())
    return sum(losses) / len(losses)
