"""AdamW, programa de learning rate y recorte de gradiente. Pendiente de TK-transformer-5."""

from collections.abc import Iterable

import torch


class AdamW:
    """Adam con corrección de sesgo y decaimiento de pesos desacoplado."""

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        learning_rate: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        raise NotImplementedError("TK-transformer-5")

    def step(self) -> None:
        raise NotImplementedError("TK-transformer-5")

    def zero_grad(self) -> None:
        raise NotImplementedError("TK-transformer-5")

    def state_dict(self) -> dict:
        raise NotImplementedError("TK-transformer-5")

    def load_state_dict(self, state: dict) -> None:
        raise NotImplementedError("TK-transformer-5")


def cosine_learning_rate(
    step: int, max_learning_rate: float, min_learning_rate: float, warmup_steps: int, total_steps: int
) -> float:
    """Sube en línea recta durante warmup_steps y baja en coseno hasta min al llegar a total_steps."""
    raise NotImplementedError("TK-transformer-5")


def clip_gradient_norm(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    """Si la norma global de los gradientes supera max_norm, los escala. Devuelve la norma original."""
    raise NotImplementedError("TK-transformer-5")
