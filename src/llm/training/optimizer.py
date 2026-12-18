"""AdamW, programa de learning rate y recorte de gradiente: cómo se mueven los pesos."""

import math
from collections.abc import Iterable

import torch


class AdamW:
    """Adam con corrección de sesgo y decaimiento de pesos desacoplado.

    Para cada peso guarda dos medias de sus gradientes pasados:
      - first_moment («hacia dónde»): media del gradiente → una dirección suavizada.
      - second_moment («cuánto se mueve»): media del gradiente al cuadrado → su tamaño típico.
    El paso es first_moment / √second_moment: los pesos con gradientes grandes y ruidosos dan
    pasos prudentes, y los de gradientes pequeños pero constantes, pasos más largos.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        learning_rate: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        self.parameters = list(parameters)
        self.learning_rate = learning_rate  # el bucle de entrenamiento lo cambia en cada paso
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.first_moment = [torch.zeros_like(parameter) for parameter in self.parameters]
        self.second_moment = [torch.zeros_like(parameter) for parameter in self.parameters]

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        beta1, beta2 = self.betas
        # Las medias empiezan en 0 y tardan en «arrancar»; estos factores lo compensan.
        bias_correction1 = 1 - beta1 ** self.step_count
        bias_correction2 = 1 - beta2 ** self.step_count
        step_size = self.learning_rate / bias_correction1
        for parameter, first, second in zip(self.parameters, self.first_moment, self.second_moment):
            if parameter.grad is None:
                continue
            gradient = parameter.grad
            # Decaimiento desacoplado: encoger un poco el peso, aparte de lo que diga el gradiente.
            parameter.mul_(1 - self.learning_rate * self.weight_decay)
            first.mul_(beta1).add_(gradient, alpha=1 - beta1)
            second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
            denominator = (second.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
            parameter.addcdiv_(first, denominator, value=-step_size)

    def zero_grad(self) -> None:
        """Borra los gradientes del paso anterior (si no, se irían sumando)."""
        for parameter in self.parameters:
            parameter.grad = None

    def state_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate, "betas": self.betas, "eps": self.eps,
            "weight_decay": self.weight_decay, "step_count": self.step_count,
            "first_moment": [tensor.clone() for tensor in self.first_moment],
            "second_moment": [tensor.clone() for tensor in self.second_moment],
        }

    def load_state_dict(self, state: dict) -> None:
        self.learning_rate, self.betas, self.eps = state["learning_rate"], tuple(state["betas"]), state["eps"]
        self.weight_decay, self.step_count = state["weight_decay"], state["step_count"]
        for target, saved in zip(self.first_moment, state["first_moment"]):
            target.copy_(saved)
        for target, saved in zip(self.second_moment, state["second_moment"]):
            target.copy_(saved)


def cosine_learning_rate(
    step: int, max_learning_rate: float, min_learning_rate: float, warmup_steps: int, total_steps: int
) -> float:
    """Sube en línea recta durante warmup_steps y baja en coseno hasta min al llegar a total_steps."""
    if step < warmup_steps:
        return max_learning_rate * step / warmup_steps
    if step >= total_steps:
        return min_learning_rate
    progress = (step - warmup_steps) / (total_steps - warmup_steps)  # de 0 a 1
    return min_learning_rate + 0.5 * (1 + math.cos(math.pi * progress)) * (max_learning_rate - min_learning_rate)


def clip_gradient_norm(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    """Si la norma global de los gradientes supera max_norm, los escala. Devuelve la norma original.

    Todo se calcula donde están los gradientes (también en la GPU) y solo se pide el número al
    final: una espera en vez de una por tensor (D-clip-sin-esperas). Las sumas van en float64,
    como antes, para que en CPU el resultado sea idéntico al de la fase 2.
    """
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    # Norma global: como si todos los gradientes fueran un único vector gigante.
    total_norm = torch.sqrt(sum(gradient.pow(2).sum().double() for gradient in gradients))
    # Factor ≤ 1: si la norma ya es pequeña, se multiplica por 1 y no cambia nada (sin «if»).
    scale = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    for gradient in gradients:
        gradient.mul_(scale)
    return total_norm.item()
