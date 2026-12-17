"""Promesas de las capas básicas (TK-transformer-2). Spec: AC-capas-vs-oficiales, D-init, D-rmsnorm-fp32, D-softmax."""

import torch
import torch.nn.functional as F

from conftest import pendiente
from llm.model.layers import Embedding, Linear, RMSNorm, SwiGLU, silu, softmax

torch.manual_seed(0)


@pendiente(2)
def test_linear_igual_que_la_oficial():
    layer = Linear(8, 5)
    inputs = torch.randn(2, 3, 8)
    assert layer.weight.shape == (5, 8)
    assert torch.allclose(layer(inputs), F.linear(inputs, layer.weight), atol=1e-5)


@pendiente(2)
def test_linear_se_inicializa_como_cs336():
    """D-init: normal truncada, std = sqrt(2/(entrada+salida)), recortada a ±3 std."""
    layer = Linear(400, 600)
    expected_std = (2 / (400 + 600)) ** 0.5
    assert abs(layer.weight.std().item() - expected_std) < 0.1 * expected_std
    assert layer.weight.abs().max().item() <= 3 * expected_std + 1e-6


@pendiente(2)
def test_embedding_igual_que_la_oficial():
    layer = Embedding(20, 6)
    token_ids = torch.tensor([[1, 5, 19], [0, 0, 7]])
    assert torch.equal(layer(token_ids), F.embedding(token_ids, layer.weight))
    assert layer(token_ids).shape == (2, 3, 6)


@pendiente(2)
def test_rmsnorm_igual_que_la_oficial():
    layer = RMSNorm(16)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(16))
    official = torch.nn.RMSNorm(16, eps=1e-5)
    with torch.no_grad():
        official.weight.copy_(layer.weight)
    inputs = torch.randn(2, 4, 16)
    assert torch.allclose(layer(inputs), official(inputs), atol=1e-5)


@pendiente(2)
def test_rmsnorm_calcula_en_float32_y_devuelve_el_tipo_de_entrada():
    layer = RMSNorm(8)
    inputs = torch.randn(3, 8).to(torch.bfloat16)
    assert layer(inputs).dtype == torch.bfloat16


@pendiente(2)
def test_softmax_igual_que_la_oficial_incluso_con_numeros_enormes():
    inputs = torch.tensor([[1.0, 2.0, 3.0], [1000.0, 1001.0, 1002.0]])
    result = softmax(inputs, dim=-1)
    assert not torch.isnan(result).any()
    assert torch.allclose(result, torch.softmax(inputs, dim=-1), atol=1e-6)
    assert torch.allclose(result.sum(dim=-1), torch.ones(2))


@pendiente(2)
def test_swiglu_igual_que_la_composicion_oficial():
    layer = SwiGLU(d_model=8, d_ff=12)
    inputs = torch.randn(2, 5, 8)
    expected = F.linear(F.silu(F.linear(inputs, layer.w1.weight)) * F.linear(inputs, layer.w3.weight), layer.w2.weight)
    assert torch.allclose(layer(inputs), expected, atol=1e-5)
    assert torch.allclose(silu(inputs), F.silu(inputs), atol=1e-6)
