"""La fábrica de RoPE y la atención (TK-transformer-3), con la forma de los tensores.

    texto → Embedding + RMSNorm (PR #19) → q/k/v → partir en cabezas → RoPE (q y k)
          → puntuaciones Q·Kᵀ/√d → máscara causal → softmax → mezcla de valores
          → juntar cabezas → proyección de salida

Uso:
    uv run python scripts/fabrica_atencion.py ["tu frase"]          # tamaño real (128, 4 cabezas de 32)
    uv run python scripts/fabrica_atencion.py --mini ["tu frase"]   # miniatura (4, 2 cabezas de 2): todo visible
"""

import math
import sys

import torch
from einops import rearrange

from llm.model.attention import MultiHeadSelfAttention, RotaryPositionalEmbedding, causal_mask, scaled_dot_product_attention
from llm.model.layers import Embedding, RMSNorm, softmax
from llm.tokenizer import Tokenizer
from llm.tokenizer.gpt2_format import piece_to_visible_text

TOKENIZER_DIR = "tokenizers/tinystories-10k"
REAL_SIZES = (128, 4)
MINI_SIZES = (4, 2)
ROPE_THETA = 10000.0
EXAMPLE_TEXT = "Once upon a time"
SHOW_ALL = False


def shape(tensor: torch.Tensor) -> str:
    return "(" + ", ".join(str(size) for size in tensor.shape) + ")"


def numbers(tensor: torch.Tensor, how_many: int = 4) -> str:
    values = tensor.flatten().tolist()
    if SHOW_ALL or len(values) <= how_many:
        return "[" + ", ".join(f"{value:+.2f}" for value in values) + "]"
    return "[" + ", ".join(f"{value:+.2f}" for value in values[:how_many]) + ", …]"


def matrix(rows: torch.Tensor, labels: list[str], indent: str = "     ") -> str:
    header = indent + " " * 8 + "".join(f"{label[:6]:>9}" for label in labels)
    lines = [header]
    for label, row in zip(labels, rows.tolist()):
        cells = "".join(f"{'−∞':>9}" if value == float("-inf") else f"{value:>9.2f}" for value in row)
        lines.append(f"{indent}{label[:7]:>7} {cells}")
    return "\n".join(lines)


def print_station(number: str, function: str, enters: str, leaves: str) -> None:
    print(f"\n━━ Estación {number} · {function}")
    print(f"   entra: {enters}")
    print(f"   sale:  {leaves}\n")


def run_factory(text: str, d_model: int, num_heads: int) -> None:
    torch.manual_seed(0)
    head_dim = d_model // num_heads
    tokenizer = Tokenizer.from_dir(TOKENIZER_DIR)
    token_ids = torch.tensor([tokenizer.encode(text)])
    labels = [piece_to_visible_text(tokenizer.vocab[token_id]) for token_id in token_ids[0].tolist()]
    sequence_length = len(labels)

    print(f"ENTRADA: {text!r} → {token_ids[0].tolist()} {labels}")
    inputs = RMSNorm(d_model)(Embedding(len(tokenizer.vocab), d_model)(token_ids))
    print(f"   Embedding + RMSNorm (PR #19): {shape(token_ids)} → {shape(inputs)}")
    for position, label in enumerate(labels):
        print(f"     {label:>7} → {numbers(inputs[0, position])}")

    rope = RotaryPositionalEmbedding(ROPE_THETA, head_dim, max_seq_len=128)
    attention = MultiHeadSelfAttention(d_model, num_heads, rope)

    print_station("1", "q_proj, k_proj, v_proj (tres Linear)", f"vectores {shape(inputs)}",
                  "consultas, claves y valores, misma forma")
    queries_flat, keys_flat, values_flat = attention.q_proj(inputs), attention.k_proj(inputs), attention.v_proj(inputs)
    for name, tensor in (("consultas Q", queries_flat), ("claves K", keys_flat), ("valores V", values_flat)):
        print(f"   {name:11} {shape(inputs)} → {shape(tensor)}   «{labels[-1]}»: {numbers(tensor[0, -1])}")

    print_station("2", "rearrange \"b s (h d) -> b h s d\"", f"{shape(queries_flat)}",
                  f"{num_heads} cabezas de {head_dim} números cada una")
    queries = rearrange(queries_flat, "b s (h d) -> b h s d", h=num_heads)
    keys = rearrange(keys_flat, "b s (h d) -> b h s d", h=num_heads)
    values = rearrange(values_flat, "b s (h d) -> b h s d", h=num_heads)
    print(f"   {shape(queries_flat)} → {shape(queries)}   (lote, cabezas, posiciones, números por cabeza)")
    print(f"   Q de «{labels[-1]}» {numbers(queries_flat[0, -1])} se reparte en: " +
          " | ".join(f"cabeza {head}: {numbers(queries[0, head, -1])}" for head in range(num_heads)))

    print_station("3", "RotaryPositionalEmbedding.__init__", f"θ={ROPE_THETA:g}, {head_dim} números por cabeza",
                  "una tabla de ángulos: posición × pareja")
    frequencies = ROPE_THETA ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    print(f"   {head_dim // 2} pareja(s) por cabeza → frecuencias (radianes por posición): {numbers(frequencies, 3)}")
    for position, label in enumerate(labels):
        angles_in_degrees = torch.rad2deg(torch.atan2(rope.sin_by_position[position], rope.cos_by_position[position]))
        print(f"   posición {position} («{label}»): ángulo de cada pareja {numbers(angles_in_degrees, 3)} grados")

    print_station("4", "RotaryPositionalEmbedding.forward (en Q y en K)", f"Q y K {shape(queries)}",
                  "los mismos vectores, girados según su posición (misma longitud)")
    positions = torch.arange(sequence_length)
    rotated_queries, rotated_keys = rope(queries, positions), rope(keys, positions)
    for position, label in enumerate(labels):
        before, after = queries[0, 0, position], rotated_queries[0, 0, position]
        print(f"   cabeza 0 · «{label}» Q {numbers(before, 2)} → {numbers(after, 2)}"
              f"   longitud {before.norm().item():.3f} → {after.norm().item():.3f}")
    print("   (los valores V no se giran: no necesitan saber la posición)")

    print_station("5", "scaled_dot_product_attention: Q·Kᵀ/√d → máscara → softmax",
                  f"Q y K girados {shape(rotated_queries)}", f"pesos de atención (1, {num_heads}, {sequence_length}, {sequence_length}): cuánto mira cada posición a cada otra")
    scores = rotated_queries @ rotated_keys.transpose(-2, -1) / math.sqrt(head_dim)
    mask = causal_mask(sequence_length)
    masked_scores = scores.masked_fill(~mask, float("-inf"))
    weights = softmax(masked_scores, dim=-1)
    print(f"   puntuaciones Q·Kᵀ/√{head_dim}: {shape(rotated_queries)} @ {shape(rotated_keys.transpose(-2, -1))} → {shape(scores)}")
    for head in range(min(num_heads, 2)):
        print(f"\n   cabeza {head} · puntuaciones (fila = quien mira, columna = a quien mira):")
        print(matrix(scores[0, head], labels))
        print(f"   cabeza {head} · con máscara causal (el futuro = −∞):")
        print(matrix(masked_scores[0, head], labels))
        print(f"   cabeza {head} · softmax por filas = PESOS DE ATENCIÓN (cada fila suma 1):")
        print(matrix(weights[0, head], labels))

    print_station("6", "pesos @ valores", f"pesos {shape(weights)} y valores {shape(values)}",
                  f"un vector nuevo por posición y cabeza {shape(values)}")
    mixed = weights @ values
    last = sequence_length - 1
    print(f"   cabeza 0 · «{labels[last]}» = " + " + ".join(
        f"{weights[0, 0, last, source].item():.2f}·V(«{labels[source]}»)" for source in range(sequence_length)))
    for source in range(sequence_length):
        print(f"       V(«{labels[source]}») = {numbers(values[0, 0, source])}")
    print(f"     = {numbers(mixed[0, 0, last])}")
    print(f"   comprobación con scaled_dot_product_attention: "
          f"{torch.allclose(scaled_dot_product_attention(rotated_queries, rotated_keys, values, mask), mixed)}")

    print_station("7", "rearrange \"b h s d -> b s (h d)\" + output_proj", f"{shape(mixed)}",
                  f"un vector de {d_model} por posición, como entró")
    joined = rearrange(mixed, "b h s d -> b s (h d)")
    output = attention.output_proj(joined)
    print(f"   juntar cabezas: {shape(mixed)} → {shape(joined)}")
    print(f"   output_proj (Linear {d_model}→{d_model}): {shape(joined)} → {shape(output)}")
    print(f"   ¿MultiHeadSelfAttention de una vez da lo mismo? {torch.allclose(attention(inputs), output, atol=1e-6)}")

    print_station("8", "comprobaciones", "la atención entera", "dos propiedades que tienen que cumplirse")
    query_vector, key_vector = torch.randn(head_dim), torch.randn(head_dim)

    def score_at(query_position: int, key_position: int) -> float:
        rotated_query = rope(query_vector[None, None], torch.tensor([[query_position]]))
        rotated_key = rope(key_vector[None, None], torch.tensor([[key_position]]))
        return (rotated_query * rotated_key).sum().item()

    print(f"   distancia: Q en 5 y K en 2 → {score_at(5, 2):+.4f} · Q en 40 y K en 37 → {score_at(40, 37):+.4f}"
          f" · Q en 40 y K en 2 → {score_at(40, 2):+.4f}")
    changed = inputs.clone()
    changed[0, -1] = torch.randn(d_model)
    same_past = torch.allclose(attention(inputs)[0, :-1], attention(changed)[0, :-1], atol=1e-6)
    print(f"   causal: cambio el vector de «{labels[-1]}» → ¿las posiciones anteriores salen igual? {same_past}")

    print(f"\nPRODUCTO: {shape(inputs)} → {shape(output)}: misma forma, pero ahora cada posición lleva")
    print("   mezclada la información de las anteriores, según los pesos de atención.")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    SHOW_ALL = "--mini" in arguments
    texts = [argument for argument in arguments if argument != "--mini"]
    d_model, num_heads = MINI_SIZES if SHOW_ALL else REAL_SIZES
    run_factory(texts[0] if texts else EXAMPLE_TEXT, d_model, num_heads)
