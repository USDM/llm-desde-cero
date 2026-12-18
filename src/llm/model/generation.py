"""Continuar un texto token a token.

    comienzo → modelo → porcentajes de la palabra siguiente → elegir una → añadirla → repetir
"""

import torch
from torch import nn

from llm.model.layers import softmax


def filter_logits(logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """Deja solo las palabras permitidas por top-k y top-p; el resto pasa a −∞. Pendiente de TK-inferencia-3."""
    raise NotImplementedError("TK-inferencia-3")


def choose_next_token(
    logits: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> int:
    """Elige el token siguiente a partir de las puntuaciones de la última posición (vocab,).

    Temperatura 0: siempre el más probable. Si no, se muestrea de softmax(puntuaciones / T):
    se colocan los porcentajes uno detrás de otro en una regla de 0 a 1 (acumulado) y se
    lanza un número al azar entre 0 y 1; gana el token en cuyo tramo cae.
    """
    if top_k is not None or top_p is not None:
        raise NotImplementedError("TK-inferencia-3")
    if temperature == 0:
        return int(logits.argmax())
    probabilities = softmax(logits / temperature, dim=-1)
    cumulative = probabilities.cumsum(dim=-1)
    random_point = torch.rand(1, generator=generator)
    chosen = int(torch.searchsorted(cumulative, random_point))
    return min(chosen, len(probabilities) - 1)  # por si el redondeo deja el acumulado un pelo por debajo de 1


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    end_of_text_id: int | None = None,
    generator: torch.Generator | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = False,  # pasará a True en TK-inferencia-2
) -> list[int]:
    """Devuelve solo los tokens nuevos. Temperatura 0 = siempre el más probable.

    Usa como contexto los últimos `model.context_length` tokens.
    """
    if use_cache:
        raise NotImplementedError("TK-inferencia-2")
    sequence = list(prompt_ids)
    new_tokens: list[int] = []
    for _ in range(max_new_tokens):
        context = sequence[-model.context_length:]  # lo que cabe en la ventana
        logits = model(torch.tensor([context]))[0, -1]  # solo interesa la última posición
        next_token = choose_next_token(logits, temperature, generator, top_k, top_p)
        new_tokens.append(next_token)
        sequence.append(next_token)
        if next_token == end_of_text_id:
            break  # el modelo dice «fin del cuento»
    return new_tokens
