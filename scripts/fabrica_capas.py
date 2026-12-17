"""La fábrica de las capas básicas (TK-transformer-2), con la forma de los tensores.

Una frase pasa por las capas en el mismo orden en que lo hará dentro del modelo (todavía
sin atención, que llega en TK-transformer-3):

    texto → tokenizador → Embedding → RMSNorm → SwiGLU (w1, silu, w3, w2) → Linear de salida → softmax

Uso:
    uv run python scripts/fabrica_capas.py ["tu frase"]          # tamaño real (128 / 384)
    uv run python scripts/fabrica_capas.py --mini ["tu frase"]   # miniatura (4 / 6): se ven todos los números
"""

import sys

import torch

from llm.model.layers import Embedding, Linear, RMSNorm, SwiGLU, silu, softmax, truncated_normal_parameter
from llm.tokenizer import Tokenizer
from llm.tokenizer.gpt2_format import piece_to_visible_text

TOKENIZER_DIR = "tokenizers/tinystories-10k"
REAL_SIZES = (128, 384)
MINI_SIZES = (4, 6)
EXAMPLE_TEXT = "Once upon a time"


def shape(tensor: torch.Tensor) -> str:
    return "(" + ", ".join(str(size) for size in tensor.shape) + ")"


SHOW_ALL = False


def first_numbers(tensor: torch.Tensor, how_many: int = 4) -> str:
    values = tensor.flatten().tolist()
    if SHOW_ALL:
        return "[" + ", ".join(f"{value:+.2f}" for value in values) + "]"
    return "[" + ", ".join(f"{value:+.3f}" for value in values[:how_many]) + ", …]"


def print_every_position(label: str, tensor: torch.Tensor, pieces: list[str]) -> None:
    """En miniatura, enseña el vector completo de cada posición."""
    if not SHOW_ALL:
        return
    print(f"   {label}:")
    for position, piece in enumerate(pieces):
        print(f"     {piece:>6} → {first_numbers(tensor[0, position])}")


def print_station(number: str, function: str, enters: str, leaves: str) -> None:
    print(f"\n━━ Estación {number} · {function}")
    print(f"   entra: {enters}")
    print(f"   sale:  {leaves}\n")


def run_factory(text: str, d_model: int, d_ff: int) -> None:
    torch.manual_seed(0)
    tokenizer = Tokenizer.from_dir(TOKENIZER_DIR)

    print_station("0", "truncated_normal_parameter (la usan Linear y Embedding)",
                  "una forma y una desviación", "un tensor de pesos al azar, recortado")
    sample = truncated_normal_parameter((400, 600), standard_deviation=0.05)
    print(f"   forma {shape(sample)} · media {sample.mean().item():+.4f} · desviación {sample.std().item():.4f}"
          f" · máximo |{sample.abs().max().item():.4f}| ≤ 3·0,05 = 0,15")

    print(f"\nENTRADA: {text!r}")
    token_ids = torch.tensor([tokenizer.encode(text)])
    pieces = [piece_to_visible_text(tokenizer.vocab[token_id]) for token_id in token_ids[0].tolist()]
    print(f"   tokenizador (fase 1) → {token_ids[0].tolist()}  {pieces}")
    print(f"   forma {shape(token_ids)} = (lote, posiciones)")

    print_station("1", f"Embedding(10000, {d_model})", f"números {shape(token_ids)}", f"un vector de {d_model} por posición")
    embedding = Embedding(tokenizer_vocab_size := len(tokenizer.vocab), d_model)
    vectors = embedding(token_ids)
    print(f"   peso de la tabla: {shape(embedding.weight)}")
    print(f"   {shape(token_ids)} → {shape(vectors)}")
    print(f"   «{pieces[0]}» → fila {token_ids[0, 0].item()} de la tabla: {first_numbers(vectors[0, 0])}")
    print(f"   ¿es exactamente la fila? {torch.equal(vectors[0, 0], embedding.weight[token_ids[0, 0]])}")
    print_every_position("vector de cada posición", vectors, pieces)

    print_station("2", f"RMSNorm({d_model})", f"vectores {shape(vectors)}", "los mismos vectores, con RMS ≈ 1")
    norm = RMSNorm(d_model)
    normalized = norm(vectors)
    rms = lambda tensor: tensor.pow(2).mean(dim=-1).sqrt()
    print(f"   {shape(vectors)} → {shape(normalized)}")
    print(f"   RMS de cada posición antes:   {[round(v, 3) for v in rms(vectors)[0].tolist()]}")
    print(f"   RMS de cada posición después: {[round(v, 3) for v in rms(normalized)[0].tolist()]}")
    print_every_position("vectores normalizados", normalized, pieces)

    print_station("3", f"SwiGLU({d_model}, {d_ff}) → Linear w1, silu, Linear w3, Linear w2",
                  f"vectores {shape(normalized)}", "vectores procesados, misma forma")
    swiglu = SwiGLU(d_model, d_ff)
    after_w1 = swiglu.w1(normalized)
    activated = silu(after_w1)
    gate = swiglu.w3(normalized)
    combined = activated * gate
    processed = swiglu.w2(combined)
    print(f"   w1 (Linear {d_model}→{d_ff}): {shape(normalized)} → {shape(after_w1)}   pesos {shape(swiglu.w1.weight)}")
    print(f"   silu:                {shape(after_w1)} → {shape(activated)}")
    print(f"        ej. «{pieces[0]}»: {first_numbers(after_w1[0, 0])} → {first_numbers(activated[0, 0])}")
    print(f"   w3 (Linear {d_model}→{d_ff}): {shape(normalized)} → {shape(gate)}   (la «puerta»)")
    print(f"   silu(w1) ⊙ w3:       {shape(activated)} ⊙ {shape(gate)} → {shape(combined)}")
    print(f"   w2 (Linear {d_ff}→{d_model}): {shape(combined)} → {shape(processed)}")
    print(f"   ¿SwiGLU de una vez da lo mismo? {torch.allclose(swiglu(normalized), processed)}")
    if SHOW_ALL:
        print(f"   «{pieces[0]}» paso a paso:")
        print(f"     entra             {first_numbers(normalized[0, 0])}")
        print(f"     w1                {first_numbers(after_w1[0, 0])}")
        print(f"     silu(w1)          {first_numbers(activated[0, 0])}")
        print(f"     w3 (puerta)       {first_numbers(gate[0, 0])}")
        print(f"     silu(w1) × w3     {first_numbers(combined[0, 0])}")
        print(f"     w2 (sale)         {first_numbers(processed[0, 0])}")

    print_station("4", f"Linear({d_model}, 10000) — la capa de salida", f"vectores {shape(processed)}",
                  "una puntuación (logit) por cada pieza del vocabulario")
    output_layer = Linear(d_model, tokenizer_vocab_size)
    logits = output_layer(processed)
    print(f"   {shape(processed)} → {shape(logits)}   pesos {shape(output_layer.weight)}")

    print_station("5", "softmax(dim=-1)", f"puntuaciones {shape(logits)}",
                  "probabilidades: cada posición suma 1")
    probabilities = softmax(logits, dim=-1)
    print(f"   {shape(logits)} → {shape(probabilities)}")
    print(f"   suma por posición: {[round(v, 4) for v in probabilities.sum(dim=-1)[0].tolist()]}")
    top = probabilities[0, -1].topk(3)
    print(f"   tras «{pieces[-1]}», las 3 más probables: " + ", ".join(
        f"{piece_to_visible_text(tokenizer.vocab[i])!r} {p:.5f}" for p, i in zip(top.values.tolist(), top.indices.tolist())))
    print(f"   (sin entrenar: todas rondan 1/10000 = 0,0001; la elección es aleatoria)")
    huge = torch.tensor([1000.0, 1001.0, 1002.0])
    print(f"\n   números enormes {huge.tolist()} → {[round(v, 4) for v in softmax(huge, dim=-1).tolist()]}"
          f"   (exp(1000) desbordaría; restar el máximo lo evita)")

    print(f"\nPRODUCTO: {shape(token_ids)} números → {shape(probabilities)} probabilidades")
    print("   (falta la atención: hoy cada posición se procesa sola, sin mirar a las demás)")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    SHOW_ALL = "--mini" in arguments
    texts = [argument for argument in arguments if argument != "--mini"]
    d_model, d_ff = MINI_SIZES if SHOW_ALL else REAL_SIZES
    run_factory(texts[0] if texts else EXAMPLE_TEXT, d_model, d_ff)
