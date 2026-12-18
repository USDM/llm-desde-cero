"""RoPE y atención causal multi-cabeza: cómo cada palabra mira a las anteriores.

Formas que se repiten:
    b = lote, s = posiciones, h = cabezas, d = números por cabeza, d_model = h · d
"""

import math

import torch
from einops import rearrange
from torch import nn

from llm.model.layers import Linear, softmax


class RotaryPositionalEmbedding(nn.Module):
    """Gira cada pareja de números del vector un ángulo que depende de su posición.

    forward: x (..., posiciones, head_dim), positions (..., posiciones) → (..., posiciones, head_dim)
    """

    def __init__(self, theta: float, head_dim: int, max_seq_len: int) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} tiene que ser par: RoPE gira parejas de números")
        # Una frecuencia por pareja: la primera gira rápido (1 radián por posición) y las
        # siguientes cada vez más despacio. Rápidas = distancias cortas; lentas = largas.
        pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)  # 0, 2, 4, …
        frequencies = theta ** (-pair_index / head_dim)  # (head_dim/2,)
        positions = torch.arange(max_seq_len, dtype=torch.float32)  # (max_seq_len,)
        angles = torch.outer(positions, frequencies)  # (max_seq_len, head_dim/2)
        # Buffers: viajan con el modelo (CPU/GPU) pero no son pesos; persistent=False porque
        # se recalculan igual al crear la capa y no hace falta guardarlos en el checkpoint.
        self.register_buffer("cos_by_position", torch.cos(angles), persistent=False)
        self.register_buffer("sin_by_position", torch.sin(angles), persistent=False)

    def forward(self, inputs: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos_by_position[positions]  # (..., posiciones, head_dim/2)
        sin = self.sin_by_position[positions]
        first_of_pair = inputs[..., 0::2]  # números 0, 2, 4, …
        second_of_pair = inputs[..., 1::2]  # números 1, 3, 5, …
        # Giro de un punto (x, y) un ángulo α: (x·cos α − y·sin α,  x·sin α + y·cos α)
        rotated_first = first_of_pair * cos - second_of_pair * sin
        rotated_second = first_of_pair * sin + second_of_pair * cos
        # Volver a intercalar: [a0, b0, a1, b1, …]
        return torch.stack([rotated_first, rotated_second], dim=-1).flatten(-2)


def scaled_dot_product_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(Q·Kᵀ / √d) · V.

    queries (..., q, d) · keys (..., k, d) · values (..., k, d_v) → (..., q, d_v)
    mask (q, k) booleana: True = se puede mirar; False = prohibido.
    """
    head_dim = queries.shape[-1]
    # Cuánto «encaja» cada consulta con cada clave: (..., q, d) @ (..., d, k) → (..., q, k)
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_dim)
    if mask is not None:
        # e^(−∞) = 0: lo prohibido recibe peso exactamente 0 tras el softmax.
        scores = scores.masked_fill(~mask, float("-inf"))
    attention_weights = softmax(scores, dim=-1)  # cada fila suma 1
    return attention_weights @ values  # (..., q, k) @ (..., k, d_v) → (..., q, d_v)


def causal_mask(sequence_length: int, device: torch.device | None = None) -> torch.Tensor:
    """Triángulo inferior de True: la posición i puede mirar las posiciones 0…i."""
    return torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=device).tril()


class KVCache:
    """Las claves (ya giradas) y los valores de las palabras ya leídas, en un bloque.

    El espacio se reserva una sola vez para `capacity` posiciones y cada vuelta escribe sus filas
    en su sitio: copiar todas las tablas en cada vuelta para añadir una fila (torch.cat) costaba
    casi tanto como lo que la caché ahorraba (medido: 2,2× frente a 3,8×).

    keys, values: (lote, cabezas, posiciones guardadas, d_cabeza) — vistas de la parte ya escrita.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self._reserved_keys: torch.Tensor | None = None
        self._reserved_values: torch.Tensor | None = None
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def append(self, new_keys: torch.Tensor, new_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Añade las claves y valores nuevos y devuelve todos (los guardados + los nuevos)."""
        batch, heads, new_positions, head_dim = new_keys.shape
        if self._length + new_positions > self.capacity:
            raise ValueError(f"La caché tiene sitio para {self.capacity} posiciones y ya hay {self._length}")
        if self._reserved_keys is None:  # primera vez: reservar el espacio completo
            self._reserved_keys = torch.empty(batch, heads, self.capacity, head_dim, dtype=new_keys.dtype, device=new_keys.device)
            self._reserved_values = torch.empty_like(self._reserved_keys)
        end = self._length + new_positions
        self._reserved_keys[:, :, self._length:end] = new_keys  # escribir las filas nuevas en su sitio
        self._reserved_values[:, :, self._length:end] = new_values
        self._length = end
        self.keys = self._reserved_keys[:, :, :end]  # vista: sin copiar nada
        self.values = self._reserved_values[:, :, :end]
        return self.keys, self.values


class MultiHeadSelfAttention(nn.Module):
    """Atención causal con varias cabezas y RoPE en consultas y claves.

    forward: (lote, posiciones, d_model) → (lote, posiciones, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} no se puede repartir entre num_heads={num_heads}")
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model)  # consultas: «qué busco»
        self.k_proj = Linear(d_model, d_model)  # claves: «qué ofrezco»
        self.v_proj = Linear(d_model, d_model)  # valores: «qué entrego si me eligen»
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def forward(self, inputs: torch.Tensor, positions: torch.Tensor | None = None, cache: KVCache | None = None) -> torch.Tensor:
        sequence_length = inputs.shape[-2]
        # Con caché, las palabras nuevas van detrás de las guardadas: sus posiciones empiezan ahí.
        first_position = cache.length if cache is not None else 0
        new_positions = torch.arange(first_position, first_position + sequence_length, device=inputs.device)
        if positions is None:
            positions = new_positions

        # (b, s, d_model) → (b, h, s, d): cada cabeza trabaja con su trozo del vector.
        queries = rearrange(self.q_proj(inputs), "b s (h d) -> b h s d", h=self.num_heads)
        keys = rearrange(self.k_proj(inputs), "b s (h d) -> b h s d", h=self.num_heads)
        values = rearrange(self.v_proj(inputs), "b s (h d) -> b h s d", h=self.num_heads)

        if self.rope is not None:
            if positions.dim() > 1:
                positions = positions.unsqueeze(-2)  # (b, s) → (b, 1, s): igual para todas las cabezas
            queries = self.rope(queries, positions)
            keys = self.rope(keys, positions)

        if cache is not None:
            keys, values = cache.append(keys, values)  # las guardadas + las nuevas (ya giradas)

        # Cada consulta nueva (en su posición) puede mirar las claves de su posición o anteriores.
        key_positions = torch.arange(keys.shape[-2], device=inputs.device)
        mask = key_positions[None, :] <= new_positions[:, None]  # (nuevas, todas)
        mixed = scaled_dot_product_attention(queries, keys, values, mask)
        # (b, h, s, d) → (b, s, d_model): se vuelven a juntar las cabezas una al lado de otra.
        return self.output_proj(rearrange(mixed, "b h s d -> b s (h d)"))
