"""Bloque Transformer y modelo de lenguaje completo. Pendiente de TK-transformer-4."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    """El modelo diminuto por defecto: ≈ 3,4 M parámetros."""

    vocab_size: int = 10000
    context_length: int = 128
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    d_ff: int = 384
    rope_theta: float = 10000.0


class TransformerBlock(nn.Module):
    """x + atención(RMSNorm(x)), y luego + SwiGLU(RMSNorm(·)) (pre-norm).

    forward: (lote, posiciones, d_model) → (lote, posiciones, d_model)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-4")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-4")


class TransformerLM(nn.Module):
    """Números → embeddings → bloques → RMSNorm final → Linear de salida.

    forward: (lote, posiciones) enteros → (lote, posiciones, vocab_size) puntuaciones (logits)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-4")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-4")


def count_parameters(model: nn.Module) -> int:
    """Cuántos números aprende el modelo."""
    raise NotImplementedError("TK-transformer-4")


def expected_parameter_count(config: ModelConfig) -> int:
    """La misma cuenta, con la fórmula: 2·V·d + capas·(4·d² + 3·d·d_ff + 2·d) + d."""
    raise NotImplementedError("TK-transformer-4")
