"""Promesas de RoPE y la atención (TK-transformer-3). Spec: AC-rope, AC-capas-vs-oficiales (atención)."""

import torch
import torch.nn.functional as F

from conftest import pendiente
from llm.model.attention import MultiHeadSelfAttention, RotaryPositionalEmbedding, scaled_dot_product_attention

torch.manual_seed(0)


def rope_reference_with_complex_numbers(inputs: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Referencia independiente: cada pareja (x0, x1) es el complejo x0 + i·x1, multiplicado por e^(i·pos·ω)."""
    head_dim = inputs.shape[-1]
    frequencies = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = positions.to(torch.float64)[..., None] * frequencies
    as_complex = torch.view_as_complex(inputs.to(torch.float64).reshape(*inputs.shape[:-1], head_dim // 2, 2).contiguous())
    rotated = as_complex * torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(rotated).reshape(inputs.shape).to(inputs.dtype)


@pendiente(3)
def test_rope_igual_que_la_referencia_con_complejos():
    rope = RotaryPositionalEmbedding(theta=10000.0, head_dim=8, max_seq_len=32)
    inputs = torch.randn(2, 6, 8)
    positions = torch.arange(6).expand(2, 6)
    assert torch.allclose(rope(inputs, positions), rope_reference_with_complex_numbers(inputs, positions, 10000.0), atol=1e-5)


@pendiente(3)
def test_rope_conserva_la_longitud_de_los_vectores():
    rope = RotaryPositionalEmbedding(theta=10000.0, head_dim=8, max_seq_len=32)
    inputs = torch.randn(1, 10, 8)
    rotated = rope(inputs, torch.arange(10)[None])
    assert torch.allclose(rotated.norm(dim=-1), inputs.norm(dim=-1), atol=1e-5)


@pendiente(3)
def test_rope_hace_que_q_por_k_dependa_solo_de_la_distancia():
    rope = RotaryPositionalEmbedding(theta=10000.0, head_dim=8, max_seq_len=64)
    query, key = torch.randn(8), torch.randn(8)

    def score(query_position: int, key_position: int) -> float:
        rotated_query = rope(query[None, None], torch.tensor([[query_position]]))
        rotated_key = rope(key[None, None], torch.tensor([[key_position]]))
        return (rotated_query * rotated_key).sum().item()

    assert abs(score(5, 2) - score(40, 37)) < 1e-4  # misma distancia (3), distinto lugar


@pendiente(3)
def test_atencion_igual_que_la_oficial_con_mascara_causal():
    queries, keys, values = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 5, 8), torch.randn(2, 4, 5, 8)
    causal_mask = torch.ones(5, 5, dtype=torch.bool).tril()
    result = scaled_dot_product_attention(queries, keys, values, causal_mask)
    assert torch.allclose(result, F.scaled_dot_product_attention(queries, keys, values, is_causal=True), atol=1e-5)


@pendiente(3)
def test_multihead_igual_que_montarla_con_piezas_oficiales():
    """Sin RoPE, nuestra atención multi-cabeza = proyectar, partir en cabezas, atención oficial y juntar."""
    attention = MultiHeadSelfAttention(d_model=16, num_heads=4, rope=None)
    inputs = torch.randn(2, 6, 16)

    def split_heads(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view(2, 6, 4, 4).transpose(1, 2)

    queries = split_heads(F.linear(inputs, attention.q_proj.weight))
    keys = split_heads(F.linear(inputs, attention.k_proj.weight))
    values = split_heads(F.linear(inputs, attention.v_proj.weight))
    mixed = F.scaled_dot_product_attention(queries, keys, values, is_causal=True).transpose(1, 2).reshape(2, 6, 16)
    expected = F.linear(mixed, attention.output_proj.weight)
    assert torch.allclose(attention(inputs), expected, atol=1e-5)
