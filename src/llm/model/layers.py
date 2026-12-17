"""Capas básicas. Pendiente de TK-transformer-2.

Convención de formas: `...` significa «cualquier número de dimensiones delante»
(lote, posiciones…). Las capas solo actúan sobre la última dimensión.
"""

import torch
from torch import nn


class Linear(nn.Module):
    """y = x · Wᵀ, sin sesgo. Peso de forma (out_features, in_features).

    forward: (..., in_features) → (..., out_features)
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-2")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-2")


class Embedding(nn.Module):
    """Tabla de vectores: cada número de token elige una fila. Peso (num_embeddings, embedding_dim).

    forward: (...) enteros → (..., embedding_dim)
    """

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-2")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-2")


class RMSNorm(nn.Module):
    """Divide cada vector por su raíz cuadrática media y multiplica por un peso aprendido.

    forward: (..., d_model) → (..., d_model)
    """

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-2")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-2")


def softmax(inputs: torch.Tensor, dim: int) -> torch.Tensor:
    """Convierte puntuaciones en probabilidades a lo largo de `dim` (misma forma)."""
    raise NotImplementedError("TK-transformer-2")


def silu(inputs: torch.Tensor) -> torch.Tensor:
    """x · sigmoide(x) (misma forma)."""
    raise NotImplementedError("TK-transformer-2")


class SwiGLU(nn.Module):
    """Capa de proceso de cada posición: W2 · (SiLU(W1·x) ⊙ W3·x).

    forward: (..., d_model) → (..., d_model), pasando por (..., d_ff)
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        raise NotImplementedError("TK-transformer-2")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TK-transformer-2")
