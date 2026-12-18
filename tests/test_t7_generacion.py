"""Promesas de generar texto (TK-transformer-7). Spec: R-generar, R-contexto, BEH-generate."""

import torch
from torch import nn

from conftest import tiny_model_config
from llm.model.generation import generate
from llm.model.transformer import TransformerLM


class AlwaysPredicts(nn.Module):
    """Modelo de mentira que siempre da la máxima puntuación al mismo token."""

    def __init__(self, favourite_token: int, vocab_size: int = 10, context_length: int = 8) -> None:
        super().__init__()
        self.favourite_token, self.vocab_size, self.context_length = favourite_token, vocab_size, context_length
        self.longest_input_seen = 0

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.longest_input_seen = max(self.longest_input_seen, token_ids.shape[1])
        logits = torch.zeros(*token_ids.shape, self.vocab_size)
        logits[..., self.favourite_token] = 10.0
        return logits


def test_temperatura_cero_elige_siempre_el_mas_probable():
    torch.manual_seed(0)
    config = tiny_model_config()
    model = TransformerLM(config)
    prompt = [1, 2, 3]
    new_tokens = generate(model, prompt, max_new_tokens=5, temperature=0.0)
    expected, sequence = [], list(prompt)
    for _ in range(5):
        next_token = model(torch.tensor([sequence]))[0, -1].argmax().item()
        expected.append(next_token)
        sequence.append(next_token)
    assert new_tokens == expected


def test_para_al_generar_fin_de_texto():
    new_tokens = generate(AlwaysPredicts(favourite_token=7), [1, 2], max_new_tokens=20, temperature=1.0, end_of_text_id=7,
                          generator=torch.Generator().manual_seed(0))  # semilla: el test no depende del azar
    assert new_tokens == [7]


def test_usa_solo_los_ultimos_tokens_que_caben_en_el_contexto():
    model = AlwaysPredicts(favourite_token=3, context_length=8)
    new_tokens = generate(model, list(range(1, 10)) * 3, max_new_tokens=4, temperature=0.0)
    assert new_tokens == [3, 3, 3, 3]
    assert model.longest_input_seen <= 8


def test_misma_semilla_mismo_texto():
    config = tiny_model_config()
    model = TransformerLM(config)
    first = generate(model, [1], 10, temperature=1.0, generator=torch.Generator().manual_seed(5))
    second = generate(model, [1], 10, temperature=1.0, generator=torch.Generator().manual_seed(5))
    assert first == second
