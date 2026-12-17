"""RoPE y atención causal multi-cabeza. Pendiente de TK-transformer-3."""

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    """Gira cada pareja de números del vector un ángulo que depende de su posición.

    forward: x (..., posiciones, head_dim), positions (..., posiciones) → (..., posiciones, head_dim)
    """

    def __init__(self, theta: float, head_dim: int, max_seq_len: int) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-3")

    def forward(self, inputs: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-3")


def scaled_dot_product_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(Q·Kᵀ / √d) · V.

    queries (..., q, d) · keys (..., k, d) · values (..., k, d_v) → (..., q, d_v)
    mask (q, k) booleana: True = se puede mirar; False = prohibido.
    """
    raise NotImplementedError("TK-transformer-3")


class MultiHeadSelfAttention(nn.Module):
    """Atención causal con varias cabezas y RoPE en consultas y claves.

    forward: (lote, posiciones, d_model) → (lote, posiciones, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-3")

    def forward(self, inputs: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-3")
