"""La fábrica del aprendizaje (TK-transformer-5): predecir → medir el error → gradientes →
recortar → AdamW mueve los pesos → el error baja → repetir.

`compute()` ejecuta el código real y devuelve todo lo intermedio (lo usa también
scripts/visual_optimizacion.py para la página animada).

Uso:  uv run python scripts/fabrica_optimizacion.py ["tu frase"]
"""

import math
import sys

import torch

from llm.model.layers import softmax
from llm.model.transformer import ModelConfig, TransformerLM, count_parameters
from llm.tokenizer import Tokenizer
from llm.tokenizer.gpt2_format import piece_to_visible_text
from llm.training.loss import cross_entropy
from llm.training.optimizer import AdamW, clip_gradient_norm, cosine_learning_rate

TOKENIZER_DIR = "tokenizers/tinystories-10k"
SMALL_CONFIG = ModelConfig(d_model=16, num_layers=2, num_heads=2, d_ff=48)
EXAMPLE_TEXT = "Once upon a time, there was a little cat."
TRAINING_STEPS, MAX_LR, MIN_LR, WARMUP = 150, 1e-2, 1e-3, 10
REAL_SCHEDULE = dict(max_learning_rate=1e-3, min_learning_rate=1e-4, warmup_steps=100, total_steps=800)
NUDGE = 1e-3


def correct_probabilities(model, inputs, targets) -> list[float]:
    with torch.no_grad():
        probabilities = softmax(model(inputs), dim=-1)[0]
    return [probabilities[position, target].item() for position, target in enumerate(targets[0].tolist())]


def final_vectors(model, inputs) -> torch.Tensor:
    """Los vectores que entran a la capa de salida (tras los bloques y la RMSNorm final)."""
    hidden = model.token_embeddings(inputs)
    for block in model.layers:
        hidden = block(hidden)
    return model.final_norm(hidden)


def compute(text: str) -> dict:
    torch.manual_seed(0)
    tokenizer = Tokenizer.from_dir(TOKENIZER_DIR)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[token_id]).replace("Ġ", " ")
    token_ids = tokenizer.encode(text)
    inputs, targets = torch.tensor([token_ids[:-1]]), torch.tensor([token_ids[1:]])
    words = [show(i) for i in token_ids]
    model = TransformerLM(SMALL_CONFIG)
    optimizer = AdamW(model.parameters(), learning_rate=MAX_LR, weight_decay=0.0)

    # 1-2. Predecir y medir el error.
    logits = model(inputs)
    loss = cross_entropy(logits, targets)
    probabilities_before = correct_probabilities(model, inputs, targets)
    manual_loss = sum(-math.log(p) for p in probabilities_before) / len(probabilities_before)

    # 3. Gradientes (retropropagación) y comprobación «a mano» con un empujoncito a un peso.
    loss.backward()
    watched_parameter = model.output_layer.weight
    watched_row = token_ids[1]  # la fila de la palabra « upon» en la capa de salida
    watched_index = (watched_row, 0)
    with torch.no_grad():
        vectors_before = final_vectors(model, inputs)[0]  # (posiciones, d_model)
        first_number_before = vectors_before[0, 0].item()  # el número que multiplica a ese peso
        all_probabilities_before = softmax(logits, dim=-1)[0]
        formula_detail = {
            "vector_pos0": [round(v, 6) for v in vectors_before[0].tolist()],
            "fila_peso": [round(v, 6) for v in watched_parameter[watched_row].tolist()],
            "suma_exp_pos0": round(torch.exp(logits[0, 0]).sum().item(), 4),
            "exp_puntuacion": round(math.exp(logits[0, 0, watched_row].item()), 6),
            "prob_upon_por_posicion": [round(all_probabilities_before[i, watched_row].item(), 8) for i in range(len(token_ids) - 1)],
            "h0_por_posicion": [round(vectors_before[i, 0].item(), 6) for i in range(len(token_ids) - 1)],
            "es_objetivo": [int(t == watched_row) for t in token_ids[1:]],
            "perdidas_posicion": [round(-math.log(p), 6) for p in probabilities_before],
        }
    chain_before = {"puntuacion": logits[0, 0, watched_row].item(), "prob": probabilities_before[0],
                    "menos_log": -math.log(probabilities_before[0]), "perdida": loss.item(), "numero_que_multiplica": first_number_before}
    gradient_value = watched_parameter.grad[watched_index].item()
    with torch.no_grad():
        watched_parameter[watched_index] += NUDGE
        nudged_loss = cross_entropy(model(inputs), targets).item()
        watched_parameter[watched_index] -= NUDGE
    gradient_rows = {
        "fila_correcta": [round(v, 6) for v in watched_parameter.grad[watched_row, :6].tolist()],
        "fila_otra": [round(v, 6) for v in watched_parameter.grad[tokenizer.encode(" dog")[0], :6].tolist()],
    }

    # 4. Recorte.
    norm_before = clip_gradient_norm(model.parameters(), max_norm=1.0)
    norm_after = math.sqrt(sum(p.grad.pow(2).sum().item() for p in model.parameters() if p.grad is not None))

    # 5. Un paso de AdamW, mirando un peso concreto.
    weight_before = watched_parameter[watched_index].item()
    clipped_gradient = watched_parameter.grad[watched_index].item()
    optimizer.learning_rate = cosine_learning_rate(1, MAX_LR, MIN_LR, WARMUP, TRAINING_STEPS)
    optimizer.step()
    position = next(i for i, parameter in enumerate(optimizer.parameters) if parameter is watched_parameter)
    adam_step = {
        "peso_antes": weight_before, "gradiente": clipped_gradient, "learning_rate": optimizer.learning_rate,
        "media_gradiente": optimizer.first_moment[position][watched_index].item(),
        "media_cuadrado": optimizer.second_moment[position][watched_index].item(),
        "peso_despues": watched_parameter[watched_index].item(),
    }
    optimizer.zero_grad()
    loss_after_one_step = cross_entropy(model(inputs), targets).item()
    with torch.no_grad():
        logits_after_one_step = model(inputs)
    probabilities_after_one_step = correct_probabilities(model, inputs, targets)
    with torch.no_grad():
        vectors_after = final_vectors(model, inputs)[0]
    formula_detail.update({
        "vector_pos0_despues": [round(v, 6) for v in vectors_after[0].tolist()],
        "fila_peso_despues": [round(v, 6) for v in watched_parameter[watched_row].tolist()],
        "suma_exp_pos0_despues": round(torch.exp(logits_after_one_step[0, 0]).sum().item(), 4),
        "exp_puntuacion_despues": round(math.exp(logits_after_one_step[0, 0, watched_row].item()), 6),
        "perdidas_posicion_despues": [round(-math.log(p), 6) for p in probabilities_after_one_step],
        "betas": list(optimizer.betas), "eps": optimizer.eps, "weight_decay": optimizer.weight_decay,
        "lr_max": MAX_LR, "warmup": WARMUP,
    })
    chain_after = {"puntuacion": logits_after_one_step[0, 0, watched_row].item(), "prob": probabilities_after_one_step[0],
                   "menos_log": -math.log(probabilities_after_one_step[0]), "perdida": loss_after_one_step}

    # 6-7. Repetir: memorizar la frase.
    curve = [{"paso": 0, "perdida": round(loss.item(), 4), "lr": 0.0}, {"paso": 1, "perdida": round(loss_after_one_step, 4), "lr": round(optimizer.learning_rate, 6)}]
    for step in range(2, TRAINING_STEPS + 1):
        optimizer.learning_rate = cosine_learning_rate(step, MAX_LR, MIN_LR, WARMUP, TRAINING_STEPS)
        optimizer.zero_grad()
        step_loss = cross_entropy(model(inputs), targets)
        step_loss.backward()
        clip_gradient_norm(model.parameters(), max_norm=1.0)
        optimizer.step()
        curve.append({"paso": step, "perdida": round(step_loss.item(), 4), "lr": round(optimizer.learning_rate, 6)})
    final_loss = cross_entropy(model(inputs), targets).item()
    probabilities_after = correct_probabilities(model, inputs, targets)

    return {
        "frase": text, "palabras": words, "ids": token_ids, "parametros": count_parameters(model),
        "config": {k: getattr(SMALL_CONFIG, k) for k in ("vocab_size", "d_model", "num_layers", "num_heads", "d_ff")},
        "perdida_inicial": round(loss.item(), 4), "perdida_a_mano": round(manual_loss, 4), "ln_vocab": round(math.log(SMALL_CONFIG.vocab_size), 4),
        "prob_antes": [round(p, 8) for p in probabilities_before], "prob_despues": [round(p, 6) for p in probabilities_after],
        "gradiente": {"palabra": show(watched_row), "valor": round(gradient_value, 6), "empujon": NUDGE,
                      "perdida_empujada": round(nudged_loss, 6), "cambio_real": round(nudged_loss - loss.item(), 8),
                      "cambio_previsto": round(gradient_value * NUDGE, 8), **gradient_rows, "otra_palabra": "dog"},
        "recorte": {"norma_antes": round(norm_before, 4), "norma_despues": round(norm_after, 4)},
        "adam": {k: round(v, 8) for k, v in adam_step.items()}, "perdida_tras_un_paso": round(loss_after_one_step, 4),
        "cadena": {"antes": {k: round(v, 8) for k, v in chain_before.items()}, "despues": {k: round(v, 8) for k, v in chain_after.items()},
                   "factor_recorte": round(min(1.0, 1.0 / (norm_before + 1e-6)), 6),
                   "prob_todas_tras_un_paso": [round(p, 8) for p in probabilities_after_one_step], "detalle": formula_detail},
        "curva": curve, "perdida_final": round(final_loss, 4), "pasos": TRAINING_STEPS,
        "lr_real": [{"paso": s, "lr": round(cosine_learning_rate(s, **REAL_SCHEDULE), 7)} for s in range(0, 801, 10)],
        "lr_real_config": REAL_SCHEDULE,
    }


def print_factory(data: dict) -> None:
    words = data["palabras"]
    pairs = list(zip(words[:-1], words[1:]))
    parameters = f"{data['parametros']:,}".replace(",", ".")
    print(f"MODELO pequeño: d_model={data['config']['d_model']}, {data['config']['num_layers']} bloques, {parameters} parámetros (al azar)")
    print(f"FRASE: {data['frase']!r} → {len(words)} tokens → {len(pairs)} predicciones")

    print("\n━━ Estación 1 · model(...) + softmax: ¿cuánto % le da a la palabra correcta?")
    for (seen, correct), p in zip(pairs, data["prob_antes"]):
        print(f"   tras «{seen.strip()}» → la correcta «{correct.strip()}» recibe {p * 100:.4f} %")

    print("\n━━ Estación 2 · cross_entropy: la pérdida = media de −log(probabilidad correcta)")
    for (seen, correct), p in zip(pairs[:3], data["prob_antes"][:3]):
        print(f"   −log({p:.8f}) = {-math.log(p):.4f}   («{correct.strip()}»)")
    print(f"   … media de las {len(pairs)} = {data['perdida_a_mano']:.4f} · cross_entropy da {data['perdida_inicial']:.4f}"
          f" · al azar sería ln(10000) = {data['ln_vocab']:.4f}")

    g = data["gradiente"]
    print("\n━━ Estación 3 · loss.backward(): un gradiente para cada uno de los pesos")
    print(f"   peso [fila «{g['palabra'].strip()}», columna 0] de la capa de salida: gradiente = {g['valor']:+.6f}")
    print(f"   comprobación: lo empujo +{g['empujon']} → la pérdida cambia {g['cambio_real']:+.8f}"
          f" (el gradiente preveía {g['cambio_previsto']:+.8f})")
    print(f"   gradientes de la fila de «{g['palabra'].strip()}» (correcta): {g['fila_correcta']}")
    print(f"   gradientes de la fila de «{g['otra_palabra']}» (incorrecta):  {g['fila_otra']}")

    print("\n━━ Estación 4 · clip_gradient_norm(…, 1.0)")
    print(f"   norma de todos los gradientes: {data['recorte']['norma_antes']:.4f} → {data['recorte']['norma_despues']:.4f}")

    a = data["adam"]
    print("\n━━ Estación 5 · AdamW.step(): el mismo peso")
    print(f"   peso {a['peso_antes']:+.6f} · gradiente (recortado) {a['gradiente']:+.8f} · learning rate {a['learning_rate']:.4f}")
    print(f"   media del gradiente {a['media_gradiente']:+.8f} · media del cuadrado {a['media_cuadrado']:.10f}")
    print(f"   peso después {a['peso_despues']:+.6f}  (cambio {a['peso_despues'] - a['peso_antes']:+.6f})")
    print(f"   pérdida: {data['perdida_inicial']:.4f} → {data['perdida_tras_un_paso']:.4f} tras un solo paso")

    print(f"\n━━ Estación 6 · repetir {data['pasos']} pasos (memorizar la frase)")
    for point in data["curva"]:
        if point["paso"] in (0, 1, 10, 25, 50, 75, 100, 125, 150):
            print(f"   paso {point['paso']:>3} · learning rate {point['lr']:.4f} · pérdida {point['perdida']:.4f}")
    print("   después de memorizar:")
    for (seen, correct), p0, p1 in zip(pairs, data["prob_antes"], data["prob_despues"]):
        print(f"   tras «{seen.strip()}» → «{correct.strip()}»: {p0 * 100:.4f} % → {p1 * 100:.2f} %")

    print("\n━━ Estación 7 · cosine_learning_rate con los ajustes reales (warmup 100, total 800)")
    for point in data["lr_real"]:
        if point["paso"] in (0, 50, 100, 200, 450, 700, 800):
            print(f"   paso {point['paso']:>3} → {point['lr']:.6f}")

    print(f"\nPRODUCTO: pérdida {data['perdida_inicial']:.4f} → {data['perdida_final']:.4f}; el modelo se sabe la frase de memoria.")


if __name__ == "__main__":
    print_factory(compute(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_TEXT))
