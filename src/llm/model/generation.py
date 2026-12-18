"""Continuar un texto token a token.

    comienzo → modelo → porcentajes de la palabra siguiente → elegir una → añadirla → repetir
"""

import torch
from torch import nn

from llm.device import model_device
from llm.model.layers import softmax
from llm.model.transformer import GenerationCache


def filter_logits(logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """Deja solo las palabras permitidas por top-k y top-p; el resto pasa a −∞ (= 0 % tras softmax).

    top-k: solo las k puntuaciones más altas.
    top-p: ordenadas de mayor a menor, el grupo más pequeño cuyos porcentajes suman al menos p
           (siempre al menos una: la primera nunca se quita).
    """
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k={top_k}: tiene que ser 1 o más")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError(f"top_p={top_p}: tiene que estar entre 0 (sin incluir) y 1")
    filtered = logits.clone()
    if top_k is not None and top_k < len(filtered):
        kth_best = filtered.topk(top_k).values[-1]  # la puntuación de la k-ésima
        filtered[filtered < kth_best] = float("-inf")
    if top_p is not None and top_p < 1:
        probabilities = softmax(filtered, dim=-1)
        sorted_probabilities, order = probabilities.sort(descending=True)
        # Lo que suman las palabras que van ANTES de cada una: si eso ya llega a p, esa sobra.
        sum_before = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
        remove_sorted = sum_before >= top_p
        filtered[order[remove_sorted]] = float("-inf")
    return filtered


def choose_next_token(
    logits: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> int:
    """Elige el token siguiente a partir de las puntuaciones de la última posición (vocab,).

    Temperatura 0: siempre el más probable (los filtros no cambian nada). Si no:
    puntuaciones ÷ temperatura → top-k → top-p → porcentajes → se colocan en una regla de 0 a 1
    (acumulado) y se lanza un número al azar entre 0 y 1; gana el token en cuyo tramo cae.
    """
    if temperature == 0:
        return int(logits.argmax())
    scaled = logits / temperature
    if top_k is not None or top_p is not None:
        scaled = filter_logits(scaled, top_k, top_p)
    probabilities = softmax(scaled, dim=-1)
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
    use_cache: bool = False,
) -> list[int]:
    """Devuelve solo los tokens nuevos. Temperatura 0 = siempre el más probable.

    Usa como contexto los últimos `model.context_length` tokens.
    """
    if use_cache:
        return generate_with_cache(model, prompt_ids, max_new_tokens, temperature, end_of_text_id, generator, top_k, top_p)
    device = model_device(model)
    sequence = list(prompt_ids)
    new_tokens: list[int] = []
    for _ in range(max_new_tokens):
        context = sequence[-model.context_length:]  # lo que cabe en la ventana
        logits = model(torch.tensor([context], device=device))[0, -1].cpu()  # solo interesa la última posición
        next_token = choose_next_token(logits, temperature, generator, top_k, top_p)
        new_tokens.append(next_token)
        sequence.append(next_token)
        if next_token == end_of_text_id:
            break  # el modelo dice «fin del cuento»
    return new_tokens


@torch.no_grad()
def generate_with_cache(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    end_of_text_id: int | None = None,
    generator: torch.Generator | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> list[int]:
    """Lo mismo que generate, pero guardando claves y valores: cada vuelta solo calcula la palabra nueva.

    1. El comienzo se procesa de una vez y llena la caché.
    2. Después, cada palabra elegida entra sola, con la caché.
    3. Si el texto ya no cabe en el contexto, se sigue como sin caché (ventana de los últimos
       tokens), para que el texto sea idéntico.
    """
    device = model_device(model)
    sequence = list(prompt_ids)
    new_tokens: list[int] = []
    cache: GenerationCache | None = GenerationCache(model.config)  # una KVCache por bloque, vacía
    logits = model(torch.tensor([sequence[-model.context_length:]], device=device), cache=cache)[0, -1].cpu()
    for _ in range(max_new_tokens):
        next_token = choose_next_token(logits, temperature, generator, top_k, top_p)
        new_tokens.append(next_token)
        sequence.append(next_token)
        if next_token == end_of_text_id or len(new_tokens) == max_new_tokens:
            break
        if cache is not None and cache.length + 1 <= model.context_length:
            logits = model(torch.tensor([[next_token]], device=device), cache=cache)[0, -1].cpu()  # solo la palabra nueva
        else:
            cache = None  # se pasó de la ventana: a partir de aquí, como sin caché
            logits = model(torch.tensor([sequence[-model.context_length:]], device=device))[0, -1].cpu()
    return new_tokens
