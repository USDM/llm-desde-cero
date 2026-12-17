"""Promesas del modelo completo (TK-transformer-4). Spec: AC-causal, AC-formas-parametros, ERR-contexto, ERR-cabezas."""

from dataclasses import replace

import pytest
import torch

from conftest import pendiente, tiny_model_config
from llm.model.transformer import ModelConfig, TransformerLM, count_parameters, expected_parameter_count

torch.manual_seed(0)


@pendiente(4)
def test_forma_de_la_salida():
    config = tiny_model_config()
    model = TransformerLM(config)
    logits = model(torch.randint(0, config.vocab_size, (3, 10)))
    assert logits.shape == (3, 10, config.vocab_size)


@pendiente(4)
def test_numero_de_parametros_coincide_con_la_formula():
    for config in (tiny_model_config(), ModelConfig()):
        assert count_parameters(TransformerLM(config)) == expected_parameter_count(config)
    assert expected_parameter_count(ModelConfig()) == 3_413_120  # ≈ 3,4 M, como dice la spec


@pendiente(4)
def test_no_mira_el_futuro():
    """AC-causal: cambiar el último token no cambia las predicciones de las posiciones anteriores."""
    config = tiny_model_config()
    model = TransformerLM(config)
    token_ids = torch.randint(0, config.vocab_size, (1, 12))
    changed = token_ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % config.vocab_size
    assert torch.allclose(model(token_ids)[:, :-1], model(changed)[:, :-1], atol=1e-6)


@pendiente(4)
def test_secuencia_mas_larga_que_el_contexto_da_error():
    config = tiny_model_config()
    model = TransformerLM(config)
    with pytest.raises(ValueError, match=str(config.context_length)):
        model(torch.zeros(1, config.context_length + 1, dtype=torch.long))


@pendiente(4)
def test_cabezas_que_no_dividen_d_model_dan_error():
    with pytest.raises(ValueError, match="num_heads"):
        TransformerLM(replace(tiny_model_config(), d_model=30, num_heads=4))
