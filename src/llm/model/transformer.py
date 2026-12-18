"""Bloque Transformer y modelo de lenguaje completo: todas las piezas conectadas.

    números (lote, posiciones)
      → Embedding                      (lote, posiciones, d_model)
      → bloque × num_layers            (lote, posiciones, d_model)
      → RMSNorm final
      → capa de salida (Linear)        (lote, posiciones, vocab_size)  ← una puntuación por palabra posible
"""

from dataclasses import dataclass

import torch
from torch import nn

from llm.model.attention import KVCache, MultiHeadSelfAttention, RotaryPositionalEmbedding
from llm.model.layers import Embedding, Linear, RMSNorm, SwiGLU


@dataclass(frozen=True)
class ModelConfig:
    """El modelo diminuto por defecto: ≈ 3,4 M parámetros."""

    vocab_size: int = 10000
    context_length: int = 128
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    d_ff: int = 384
    rope_theta: float = 10000.0


class GenerationCache:
    """Una KVCache por bloque y cuántas posiciones llevan guardadas."""

    def __init__(self, config: ModelConfig) -> None:
        self.layers = [KVCache(config.context_length) for _ in range(config.num_layers)]

    @property
    def length(self) -> int:
        return self.layers[0].length


def check_heads_divide_model(config: ModelConfig) -> None:
    if config.d_model % config.num_heads != 0:
        raise ValueError(
            f"d_model={config.d_model} no se puede repartir entre num_heads={config.num_heads}: "
            "cada cabeza tiene que recibir el mismo número de números"
        )


class TransformerBlock(nn.Module):
    """x + atención(RMSNorm(x)), y luego + SwiGLU(RMSNorm(·)) (pre-norm).

    forward: (lote, posiciones, d_model) → (lote, posiciones, d_model)
    """

    def __init__(self, config: ModelConfig, rope: RotaryPositionalEmbedding | None = None) -> None:
        super().__init__()
        check_heads_divide_model(config)
        if rope is None:
            rope = RotaryPositionalEmbedding(config.rope_theta, config.d_model // config.num_heads, config.context_length)
        self.attention_norm = RMSNorm(config.d_model)
        self.attention = MultiHeadSelfAttention(config.d_model, config.num_heads, rope)
        self.feed_forward_norm = RMSNorm(config.d_model)
        self.feed_forward = SwiGLU(config.d_model, config.d_ff)

    def forward(self, inputs: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        # Atajo residual: el vector original pasa tal cual y la atención solo le SUMA una
        # corrección. Así, con muchos bloques apilados, nada de lo anterior se pierde.
        after_attention = inputs + self.attention(self.attention_norm(inputs), cache=cache)
        return after_attention + self.feed_forward(self.feed_forward_norm(after_attention))


class TransformerLM(nn.Module):
    """Números → embeddings → bloques → RMSNorm final → Linear de salida.

    forward: (lote, posiciones) enteros → (lote, posiciones, vocab_size) puntuaciones (logits)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        check_heads_divide_model(config)
        self.config = config
        self.context_length = config.context_length
        self.token_embeddings = Embedding(config.vocab_size, config.d_model)
        # Una sola tabla de giros para todos los bloques: los ángulos son los mismos.
        shared_rope = RotaryPositionalEmbedding(config.rope_theta, config.d_model // config.num_heads, config.context_length)
        self.layers = nn.ModuleList(TransformerBlock(config, shared_rope) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.d_model)
        self.output_layer = Linear(config.d_model, config.vocab_size)

    def forward(self, token_ids: torch.Tensor, cache: GenerationCache | None = None) -> torch.Tensor:
        sequence_length = token_ids.shape[-1]
        already_cached = cache.length if cache is not None else 0
        if already_cached + sequence_length > self.context_length:
            if cache is not None:
                raise ValueError(
                    f"Con la caché ya hay {already_cached} tokens y llegan {sequence_length}: "
                    f"se pasaría del contexto máximo ({self.context_length})"
                )
            raise ValueError(
                f"La secuencia tiene {sequence_length} tokens y el contexto máximo es {self.context_length}"
            )
        hidden = self.token_embeddings(token_ids)  # (lote, posiciones, d_model)
        layer_caches = cache.layers if cache is not None else [None] * len(self.layers)
        for block, layer_cache in zip(self.layers, layer_caches):
            hidden = block(hidden, cache=layer_cache)  # misma forma en cada bloque
        return self.output_layer(self.final_norm(hidden))  # (lote, posiciones, vocab_size)


def count_parameters(model: nn.Module) -> int:
    """Cuántos números aprende el modelo (los buffers de RoPE no cuentan: no se aprenden)."""
    return sum(parameter.numel() for parameter in model.parameters())


def expected_parameter_count(config: ModelConfig) -> int:
    """La misma cuenta, con la fórmula: 2·V·d + capas·(4·d² + 3·d·d_ff + 2·d) + d."""
    embedding_and_output = 2 * config.vocab_size * config.d_model
    attention = 4 * config.d_model * config.d_model  # W_Q, W_K, W_V, output_proj
    feed_forward = 3 * config.d_model * config.d_ff  # w1, w3, w2
    norms_in_block = 2 * config.d_model  # dos RMSNorm por bloque
    per_block = attention + feed_forward + norms_in_block
    return embedding_and_output + config.num_layers * per_block + config.d_model  # + RMSNorm final
