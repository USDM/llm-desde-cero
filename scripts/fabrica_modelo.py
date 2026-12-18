"""La fábrica del modelo completo (TK-transformer-4): de números a una predicción por posición.

    números → Embedding → [bloque: RMSNorm → atención → + atajo → RMSNorm → SwiGLU → + atajo] × capas
            → RMSNorm final → capa de salida → probabilidades de la palabra siguiente

`compute()` ejecuta el modelo real y devuelve todos los tensores intermedios (lo usa también
scripts/visual_modelo.py para la página animada).

Uso:
    uv run python scripts/fabrica_modelo.py --mini ["tu frase"]   # 4 números, 2 cabezas, 2 bloques
    uv run python scripts/fabrica_modelo.py ["tu frase"]          # tamaño real: 128, 4 cabezas, 4 bloques
"""

import math
import sys
from dataclasses import replace

import torch
from einops import rearrange

from llm.model.layers import silu, softmax
from llm.model.transformer import ModelConfig, TransformerLM, count_parameters, expected_parameter_count
from llm.tokenizer import Tokenizer
from llm.tokenizer.gpt2_format import piece_to_visible_text

TOKENIZER_DIR = "tokenizers/tinystories-10k"
MINI_CONFIG = ModelConfig(d_model=4, num_layers=2, num_heads=2, d_ff=6)
EXAMPLE_TEXT = "Once upon a time"
CHANGED_LAST_WORD = " dog"


def rounded(tensor: torch.Tensor):
    return [round(value, 4) for value in tensor.tolist()] if tensor.dim() == 1 else [rounded(row) for row in tensor]


def follow_last_word(model: TransformerLM, ids: torch.Tensor, probabilities: torch.Tensor) -> dict:
    """«Cómo se conecta todo»: la última palabra por el bloque 1, cuenta a cuenta, comprobada contra el código."""
    block = model.layers[0]
    attention, heads = block.attention, block.attention.num_heads
    last = ids.shape[-1] - 1
    x = model.token_embeddings(ids)[0]  # (posiciones, d_model)
    rms_1 = torch.sqrt(x.pow(2).mean(dim=-1) + block.attention_norm.eps)
    n_1 = x / rms_1[:, None] * block.attention_norm.weight
    assert torch.allclose(n_1, block.attention_norm(x), atol=1e-6)
    split = lambda tensor: rearrange(tensor, "s (h d) -> h s d", h=heads)
    q, k, v = split(n_1 @ attention.q_proj.weight.T), split(n_1 @ attention.k_proj.weight.T), split(n_1 @ attention.v_proj.weight.T)
    positions = torch.arange(ids.shape[-1])
    q_rot, k_rot = attention.rope(q, positions), attention.rope(k, positions)
    head_dim = q.shape[-1]
    scores = torch.einsum("hd,hsd->hs", q_rot[:, last], k_rot[:, : last + 1]) / math.sqrt(head_dim)  # (cabezas, posiciones)
    weights = softmax(scores, dim=-1)
    mixed = torch.einsum("hj,hjd->hd", weights, v[:, : last + 1])  # (cabezas, head_dim)
    joined = mixed.flatten()
    attention_out = joined @ attention.output_proj.weight.T
    assert torch.allclose(attention_out, block.attention(n_1[None])[0, last], atol=1e-5)
    after_attention = x[last] + attention_out
    rms_2 = torch.sqrt(after_attention.pow(2).mean() + block.feed_forward_norm.eps)
    n_2 = after_attention / rms_2 * block.feed_forward_norm.weight
    w1_n, w3_n = n_2 @ block.feed_forward.w1.weight.T, n_2 @ block.feed_forward.w3.weight.T
    gated = silu(w1_n) * w3_n
    feed_forward_out = gated @ block.feed_forward.w2.weight.T
    after_block = after_attention + feed_forward_out
    assert torch.allclose(after_block, block(x[None])[0, last], atol=1e-5)
    hidden = x[None]
    for layer in model.layers:
        hidden = layer(hidden)
    before_final = hidden[0, last]
    rms_final = torch.sqrt(before_final.pow(2).mean() + model.final_norm.eps)
    final = before_final / rms_final * model.final_norm.weight
    logits = final @ model.output_layer.weight.T
    best = int(logits.argmax())
    exponentials_sum = torch.exp(logits - logits.max()).sum()
    assert math.isclose(math.exp(logits[best] - logits.max()) / exponentials_sum, probabilities[0, last, best].item(), rel_tol=1e-4)
    r = lambda tensor: rounded(tensor) if tensor.dim() else round(tensor.item(), 4)
    return {
        "posicion": last, "x": r(x[last]), "rms_1": r(rms_1[last]), "n_1": r(n_1[last]),
        "W_Q_fila0": r(attention.q_proj.weight[0]), "q": r(q[:, last]), "angulo": round(float(last), 4),
        "q_girada": r(q_rot[:, last]), "k_girada_0": r(k_rot[0, : last + 1]), "v_0": r(v[0, : last + 1]),
        "puntuaciones": r(scores), "pesos": r(weights), "mezcla": r(mixed), "juntas": r(joined),
        "atencion": r(attention_out), "tras_atencion": r(after_attention), "rms_2": r(rms_2), "n_2": r(n_2),
        "w1_n": r(w1_n), "silu": r(silu(w1_n)), "w3_n": r(w3_n), "producto": r(gated), "swiglu": r(feed_forward_out),
        "sale_bloque_1": r(after_block), "antes_norma_final": r(before_final), "rms_final": r(rms_final), "final": r(final),
        "mejor": best, "fila_mejor": r(model.output_layer.weight[best]), "logit_mejor": r(logits[best]),
        "logit_max": r(logits.max()), "suma_exponenciales": round(exponentials_sum.item(), 4),
        "prob_mejor": round(probabilities[0, last, best].item(), 8),
    }


def compute(text: str, config: ModelConfig) -> dict:
    torch.manual_seed(0)
    tokenizer = Tokenizer.from_dir(TOKENIZER_DIR)
    token_ids = tokenizer.encode(text)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[token_id]).replace("Ġ", " ")
    words = [show(token_id) for token_id in token_ids]
    model = TransformerLM(config)

    with torch.no_grad():
        ids = torch.tensor([token_ids])
        hidden = model.token_embeddings(ids)
        steps = {"embedding": rounded(hidden[0]), "bloques": []}
        for block in model.layers:
            normalized = block.attention_norm(hidden)
            attention_out = block.attention(normalized)
            after_attention = hidden + attention_out
            normalized_2 = block.feed_forward_norm(after_attention)
            feed_forward_out = block.feed_forward(normalized_2)
            after_block = after_attention + feed_forward_out
            assert torch.allclose(block(hidden), after_block, atol=1e-6)
            steps["bloques"].append({
                "entra": rounded(hidden[0]), "norm1": rounded(normalized[0]), "atencion": rounded(attention_out[0]),
                "tras_atencion": rounded(after_attention[0]), "norm2": rounded(normalized_2[0]),
                "swiglu": rounded(feed_forward_out[0]), "sale": rounded(after_block[0]),
            })
            hidden = after_block
        final = model.final_norm(hidden)
        logits = model.output_layer(final)
        assert torch.allclose(model(ids), logits, atol=1e-6)
        probabilities = softmax(logits, dim=-1)

        predictions = []
        for position in range(len(token_ids)):
            top = probabilities[0, position].topk(3)
            real_next = token_ids[position + 1] if position + 1 < len(token_ids) else None
            predictions.append({
                "top": [[show(i), round(p, 6), round(logits[0, position, i].item(), 4)] for p, i in zip(top.values.tolist(), top.indices.tolist())],
                "siguiente_real": show(real_next) if real_next is not None else None,
                "prob_siguiente_real": round(probabilities[0, position, real_next].item(), 6) if real_next is not None else None,
                "min_logit": round(logits[0, position].min().item(), 4), "max_logit": round(logits[0, position].max().item(), 4),
            })

        connection = follow_last_word(model, ids, probabilities)

        changed_ids = token_ids[:-1] + tokenizer.encode(CHANGED_LAST_WORD)
        changed_logits = model(torch.tensor([changed_ids]))
        causal_same = torch.allclose(changed_logits[0, :-1], logits[0, :-1], atol=1e-6)

    per_block_attention = 4 * config.d_model ** 2
    per_block_swiglu = 3 * config.d_model * config.d_ff
    return {
        "conexion": connection,
        "frase": text, "palabras": words, "ids": token_ids,
        "config": {k: getattr(config, k) for k in ("vocab_size", "context_length", "d_model", "num_layers", "num_heads", "d_ff")},
        **steps, "norma_final": rounded(final[0]),
        "logits_primeros": rounded(logits[0, :, :6]), "predicciones": predictions,
        "causal": {"palabra_cambiada": CHANGED_LAST_WORD.strip(), "anteriores_iguales": causal_same},
        "parametros": {
            "total": count_parameters(model), "formula": expected_parameter_count(config),
            "partes": [["Embedding (tabla de entrada)", config.vocab_size * config.d_model],
                       [f"Atención (4 matrices × {config.num_layers} bloques)", per_block_attention * config.num_layers],
                       [f"SwiGLU (3 matrices × {config.num_layers} bloques)", per_block_swiglu * config.num_layers],
                       ["RMSNorm (todas)", 2 * config.d_model * config.num_layers + config.d_model],
                       ["Capa de salida", config.vocab_size * config.d_model]],
        },
        "real_parametros": expected_parameter_count(ModelConfig()),
    }


def shape(rows: list) -> str:
    return f"({len(rows)} palabras × {len(rows[0])} números)"


def numbers(values: list, mini: bool) -> str:
    shown = values if mini else values[:4]
    return "[" + ", ".join(f"{v:+.2f}" for v in shown) + ("]" if mini else ", …]")


def print_station(number: str, function: str, enters: str, leaves: str) -> None:
    print(f"\n━━ Estación {number} · {function}\n   entra: {enters}\n   sale:  {leaves}\n")


def print_factory(data: dict, mini: bool) -> None:
    words, last = data["palabras"], len(data["palabras"]) - 1
    config = data["config"]
    print(f"MODELO: d_model={config['d_model']}, {config['num_heads']} cabezas, {config['num_layers']} bloques, d_ff={config['d_ff']}, "
          f"vocabulario {config['vocab_size']}")
    print(f"ENTRADA: {data['frase']!r} → {data['ids']} {[w for w in words]}   forma (1, {len(words)})")

    print_station("1", "token_embeddings (Embedding)", "los números", "un vector por palabra " + shape(data["embedding"]))
    for word, vector in zip(words, data["embedding"]):
        print(f"   {word:>7} → {numbers(vector, mini)}")

    for index, block in enumerate(data["bloques"], start=1):
        print_station(f"{index + 1}", f"bloque {index} (TransformerBlock)", f"vectores {shape(block['entra'])}", "vectores corregidos, misma forma")
        print(f"   seguimos a «{words[last].strip()}»:")
        print(f"     entra                         {numbers(block['entra'][last], mini)}")
        print(f"     a) attention_norm (RMSNorm)   {numbers(block['norm1'][last], mini)}")
        print(f"     b) attention                  {numbers(block['atencion'][last], mini)}   ← la corrección que propone la atención")
        print(f"     c) entra + atención (atajo)   {numbers(block['tras_atencion'][last], mini)}")
        print(f"     d) feed_forward_norm          {numbers(block['norm2'][last], mini)}")
        print(f"     e) feed_forward (SwiGLU)      {numbers(block['swiglu'][last], mini)}   ← la corrección que propone SwiGLU")
        print(f"     f) c + SwiGLU (atajo)         {numbers(block['sale'][last], mini)}   = sale del bloque")

    number = len(data["bloques"]) + 2
    print_station(str(number), "final_norm (RMSNorm)", "la salida del último bloque", "los mismos vectores, normalizados")
    print(f"   «{words[last].strip()}» → {numbers(data['norma_final'][last], mini)}")

    print_station(str(number + 1), "output_layer (Linear d_model → 10000)", f"vectores {shape(data['norma_final'])}",
                  f"(1, {len(words)}, {config['vocab_size']}): una puntuación por palabra posible, en cada posición")
    for word, prediction, first in zip(words, data["predicciones"], data["logits_primeros"]):
        print(f"   tras «{word.strip()}»: puntuaciones entre {prediction['min_logit']:+.4f} y {prediction['max_logit']:+.4f}"
              f" (las 6 primeras: {', '.join(f'{v:+.3f}' for v in first)})")

    print_station(str(number + 2), "softmax → probabilidades de la palabra siguiente", "puntuaciones", "porcentajes que suman 100 %")
    for word, prediction in zip(words, data["predicciones"]):
        top = ", ".join(f"{w.strip()!r} {p * 100:.4f} %" for w, p, _ in prediction["top"])
        real = (f" · la de verdad, {prediction['siguiente_real'].strip()!r}: {prediction['prob_siguiente_real'] * 100:.4f} %"
                if prediction["siguiente_real"] else "")
        print(f"   tras «{word.strip()}» → {top}{real}")
    print("   (sin entrenar: todo ronda 1/10.000 = 0,01 %; aprender es subir el % de la palabra de verdad)")

    print_station(str(number + 3), "comprobaciones", "el modelo entero", "dos propiedades y la cuenta de parámetros")
    print(f"   causal: cambio la última palabra por «{data['causal']['palabra_cambiada']}» → "
          f"¿las predicciones anteriores son iguales? {data['causal']['anteriores_iguales']}")
    parameters = data["parametros"]
    print(f"   parámetros: count_parameters = {parameters['total']:,} · expected_parameter_count = {parameters['formula']:,}".replace(",", "."))
    for name, amount in parameters["partes"]:
        print(f"     {name:38} {amount:>10,}".replace(",", "."))
    print(f"   modelo real (config por defecto): {data['real_parametros']:,} parámetros".replace(",", "."))

    print(f"\nPRODUCTO: (1, {len(words)}) números → (1, {len(words)}, {config['vocab_size']}) probabilidades de la palabra siguiente")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    mini = "--mini" in arguments
    texts = [argument for argument in arguments if argument != "--mini"]
    print_factory(compute(texts[0] if texts else EXAMPLE_TEXT, MINI_CONFIG if mini else ModelConfig()), mini)
