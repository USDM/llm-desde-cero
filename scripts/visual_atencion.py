"""Genera docs/visual/atencion.html (una página con scroll por bloques) y
docs/visual/atencion-diapositivas.html: la atención animada con los números REALES.

Ejecuta las mismas piezas y la misma miniatura que scripts/fabrica_atencion.py --mini
(semilla 0, «Once upon a time», 4 números en 2 cabezas de 2), guarda todos los tensores
intermedios en JSON y los inyecta en las plantillas de scripts/plantillas/.

Uso:
    uv run python scripts/visual_atencion.py ["tu frase"]
    # y abrir docs/visual/atencion.html en el navegador
"""

import json
import math
import sys
from pathlib import Path

import torch
from einops import rearrange

from llm.model.attention import MultiHeadSelfAttention, RotaryPositionalEmbedding, causal_mask
from llm.model.layers import Embedding, RMSNorm, softmax
from llm.tokenizer import Tokenizer
from llm.tokenizer.gpt2_format import piece_to_visible_text

ROOT = Path(__file__).parent.parent
PAGES = {  # plantilla → página generada
    ROOT / "scripts" / "plantillas" / "visual_atencion_scroll.html": ROOT / "docs" / "visual" / "atencion.html",
    ROOT / "scripts" / "plantillas" / "visual_atencion.html": ROOT / "docs" / "visual" / "atencion-diapositivas.html",
}
D_MODEL, NUM_HEADS, ROPE_THETA = 4, 2, 10000.0


def as_list(tensor: torch.Tensor) -> list:
    return [[None if value == float("-inf") else round(value, 4) for value in row] if isinstance(row, list) else
            (None if row == float("-inf") else round(row, 4)) for row in tensor.tolist()]


def nested(tensor: torch.Tensor):
    def clean(value):
        if isinstance(value, list):
            return [clean(item) for item in value]
        return None if value == float("-inf") else round(value, 4)
    return clean(tensor.tolist())


def export(text: str) -> dict:
    torch.manual_seed(0)
    head_dim = D_MODEL // NUM_HEADS
    tokenizer = Tokenizer.from_dir(ROOT / "tokenizers" / "tinystories-10k")
    token_ids = tokenizer.encode(text)
    words = [piece_to_visible_text(tokenizer.vocab[token_id]).replace("Ġ", " ") for token_id in token_ids]
    inputs = RMSNorm(D_MODEL)(Embedding(len(tokenizer.vocab), D_MODEL)(torch.tensor([token_ids])))
    rope = RotaryPositionalEmbedding(ROPE_THETA, head_dim, max_seq_len=128)
    attention = MultiHeadSelfAttention(D_MODEL, NUM_HEADS, rope)

    with torch.no_grad():
        queries_flat, keys_flat, values_flat = attention.q_proj(inputs), attention.k_proj(inputs), attention.v_proj(inputs)
        split = lambda tensor: rearrange(tensor, "b s (h d) -> b h s d", h=NUM_HEADS)
        queries, keys, values = split(queries_flat), split(keys_flat), split(values_flat)
        positions = torch.arange(len(words))
        rotated_queries, rotated_keys = rope(queries, positions), rope(keys, positions)
        scores = rotated_queries @ rotated_keys.transpose(-2, -1) / math.sqrt(head_dim)
        masked = scores.masked_fill(~causal_mask(len(words)), float("-inf"))
        weights = softmax(masked, dim=-1)
        mixed = weights @ values
        joined = rearrange(mixed, "b h s d -> b s (h d)")
        output = attention.output_proj(joined)
        assert torch.allclose(attention(inputs), output, atol=1e-6)

    angles = [math.degrees(math.atan2(rope.sin_by_position[p, 0].item(), rope.cos_by_position[p, 0].item())) % 360
              for p in range(len(words))]
    return {
        "frase": text, "palabras": words, "ids": token_ids, "d_model": D_MODEL, "cabezas": NUM_HEADS,
        "x": nested(inputs[0]), "W_Q": nested(attention.q_proj.weight), "W_O": nested(attention.output_proj.weight),
        "Q": nested(queries_flat[0]), "K": nested(keys_flat[0]), "V": nested(values_flat[0]),
        "q": nested(queries[0]), "k": nested(keys[0]), "v": nested(values[0]),
        "angulos": [round(angle, 2) for angle in angles],
        "q_girada": nested(rotated_queries[0]), "k_girada": nested(rotated_keys[0]),
        "puntuaciones": nested(scores[0]), "con_mascara": nested(masked[0]), "pesos": nested(weights[0]),
        "mezcla": nested(mixed[0]), "juntas": nested(joined[0]), "salida": nested(output[0]),
    }


if __name__ == "__main__":
    data = export(sys.argv[1] if len(sys.argv) > 1 else "Once upon a time")
    for template, output in PAGES.items():
        html = template.read_text(encoding="utf-8").replace("__DATOS__", json.dumps(data, ensure_ascii=False))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(html, encoding="utf-8")
        print(f"Escrito {output}")
