"""Un paso de entrenamiento, sus ajustes y la medida con cuentos no vistos."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from llm.device import autocast, model_device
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
    device: torch.device | None = None,
    precision: torch.dtype = torch.float32,
) -> float:
    """Ajusta el LR del paso, saca un lote, calcula la pérdida, retropropaga, recorta y corrige.

    Devuelve la pérdida del lote. `device`: dónde está el modelo (por defecto, donde estén sus pesos);
    `precision`: bfloat16 hace las multiplicaciones en 16 bits (los pesos y la pérdida siguen en 32).
    """
    device = device or model_device(model)
    optimizer.learning_rate = cosine_learning_rate(
        step, settings.max_learning_rate, settings.min_learning_rate, settings.warmup_steps, settings.total_steps
    )
    inputs, targets = get_batch(train_tokens, settings.batch_size, model.context_length, generator)
    inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)  # el lote viaja a la GPU
    optimizer.zero_grad()
    with autocast(device, precision):
        logits = model(inputs)
    loss = cross_entropy(logits.float(), targets)  # la pérdida, siempre en 32 bits (D-bf16-autocast)
    loss.backward()
    clip_gradient_norm(model.parameters(), settings.grad_clip)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def estimate_validation_loss(
    model: nn.Module, validation_tokens: np.ndarray, batch_size: int, number_of_batches: int = 8,
    precision: torch.dtype = torch.float32,
) -> float:
    """Pérdida media en lotes de cuentos que el modelo nunca usa para aprender."""
    device = model_device(model)
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    losses = []
    for _ in range(number_of_batches):
        inputs, targets = get_batch(validation_tokens, batch_size, model.context_length, generator)
        with autocast(device, precision):
            logits = model(inputs.to(device))
        losses.append(cross_entropy(logits.float(), targets.to(device)).item())
    return sum(losses) / len(losses)
