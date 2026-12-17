"""Continuar un texto token a token. Pendiente de TK-transformer-7."""

import torch
from torch import nn


def generate(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    end_of_text_id: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Devuelve solo los tokens nuevos. Temperatura 0 = siempre el más probable.

    Usa como contexto los últimos `model.context_length` tokens.
    """
    raise NotImplementedError("TK-transformer-7")
