"""Capas básicas: las piezas pequeñas con las que se construye todo el modelo.

Convención de formas: `...` significa «cualquier número de dimensiones delante» (lote,
posiciones…). Estas capas solo actúan sobre la última dimensión: lo que le hacen a un vector
se lo hacen igual a todos los vectores del lote y de todas las posiciones.
"""

import math

import torch
from torch import nn

TRUNCATION_IN_STANDARD_DEVIATIONS = 3.0


def truncated_normal_parameter(shape: tuple[int, ...], standard_deviation: float) -> nn.Parameter:
    """Números al azar de una normal con media 0, recortados a ±3 desviaciones (D-init).

    Recortar evita que, por mala suerte, algún peso empiece enorme.
    """
    weights = torch.empty(shape)
    limit = TRUNCATION_IN_STANDARD_DEVIATIONS * standard_deviation
    nn.init.trunc_normal_(weights, mean=0.0, std=standard_deviation, a=-limit, b=limit)
    return nn.Parameter(weights)


class Linear(nn.Module):
    """y = x · Wᵀ, sin sesgo. Peso de forma (out_features, in_features).

    forward: (..., in_features) → (..., out_features)
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        # Con esta desviación, la «energía» de los vectores se mantiene parecida al pasar
        # por la capa: ni se apaga ni se dispara capa tras capa.
        standard_deviation = math.sqrt(2.0 / (in_features + out_features))
        self.weight = truncated_normal_parameter((out_features, in_features), standard_deviation)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # `@` multiplica matrices sobre las dos últimas dimensiones y repite para las demás.
        return inputs @ self.weight.T


class Embedding(nn.Module):
    """Tabla de vectores: cada número de token elige una fila. Peso (num_embeddings, embedding_dim).

    forward: (...) enteros → (..., embedding_dim)
    """

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.weight = truncated_normal_parameter((num_embeddings, embedding_dim), standard_deviation=1.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Indexar con un tensor de enteros copia las filas pedidas: el token 453 → la fila 453.
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Divide cada vector por su raíz cuadrática media y multiplica por un peso aprendido.

    forward: (..., d_model) → (..., d_model)
    """

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # Empieza en 1: al principio la capa solo normaliza; el modelo aprende a reescalar.
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        input_dtype = inputs.dtype
        inputs_in_float32 = inputs.to(torch.float32)  # D-rmsnorm-fp32
        # (..., d_model) → (..., 1): la RMS de cada vector. keepdim para poder dividir después.
        root_mean_square = torch.sqrt(inputs_in_float32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = inputs_in_float32 / root_mean_square
        return (normalized * self.weight).to(input_dtype)


def softmax(inputs: torch.Tensor, dim: int) -> torch.Tensor:
    """Convierte puntuaciones en probabilidades a lo largo de `dim` (misma forma).

    Restar el máximo no cambia el resultado (se cancela arriba y abajo), pero evita
    exp(1000) = infinito (D-softmax).
    """
    shifted = inputs - inputs.max(dim=dim, keepdim=True).values
    exponentials = torch.exp(shifted)
    return exponentials / exponentials.sum(dim=dim, keepdim=True)


def silu(inputs: torch.Tensor) -> torch.Tensor:
    """x · sigmoide(x) (misma forma). Deja pasar los positivos y apaga suavemente los negativos."""
    sigmoid = 1.0 / (1.0 + torch.exp(-inputs))
    return inputs * sigmoid


class SwiGLU(nn.Module):
    """Capa de proceso de cada posición: W2 · (SiLU(W1·x) ⊙ W3·x).

    forward: (..., d_model) → (..., d_model), pasando por (..., d_ff)
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff)  # rama que se activa con SiLU
        self.w3 = Linear(d_model, d_ff)  # rama «puerta» que multiplica a la anterior
        self.w2 = Linear(d_ff, d_model)  # vuelta al tamaño original

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        activated = silu(self.w1(inputs))  # (..., d_ff)
        gate = self.w3(inputs)  # (..., d_ff)
        return self.w2(activated * gate)  # (..., d_model)
