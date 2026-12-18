"""La fábrica de generar texto (TK-transformer-7): cómo elige el modelo cada palabra.

    comienzo → modelo → puntuaciones de la última posición → ÷ temperatura → softmax
             → acumulado → número al azar → token elegido → se añade → repetir

`compute()` devuelve todo lo intermedio (lo usa scripts/visual_generar.py).

Uso:  uv run python scripts/fabrica_generar.py [carpeta_del_entrenamiento] ["tu comienzo"]
"""

import sys
from pathlib import Path

import torch

from llm.generate import END_OF_TEXT, load_trained_model
from llm.model.generation import choose_next_token, generate
from llm.model.layers import softmax
from llm.tokenizer.gpt2_format import piece_to_visible_text

ROOT = Path(__file__).parent.parent
PROMPT = "Once upon a time"
TEMPERATURE, SEED, TRACED_STEPS, TOP = 0.8, 0, 8, 6


def compute(run_dir: Path, prompt: str = PROMPT) -> dict:
    trained, tokenizer, last_step = load_trained_model(run_dir, None)
    untrained, _, _ = load_trained_model(run_dir, 0)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[int(token_id)]).replace("Ġ", "␣").replace("Ċ", "⏎")
    end_of_text_id = tokenizer.id_by_piece[END_OF_TEXT.encode("utf-8")]
    prompt_ids = tokenizer.encode(prompt)

    # Seguir paso a paso las primeras palabras, con el mismo generador que usa generate().
    generator = torch.Generator().manual_seed(SEED)
    sequence, traced = list(prompt_ids), []
    with torch.no_grad():
        for _ in range(TRACED_STEPS):
            logits = trained(torch.tensor([sequence[-trained.context_length:]]))[0, -1]
            probabilities = softmax(logits / TEMPERATURE, dim=-1)
            check_generator = torch.Generator(); check_generator.set_state(generator.get_state())
            random_point = torch.rand(1, generator=generator).item()
            chosen = choose_next_token(logits, TEMPERATURE, check_generator)
            top = probabilities.topk(TOP)
            # El tramo del elegido en la regla acumulada (en el orden del vocabulario).
            cumulative = probabilities.cumsum(-1)
            low = (cumulative[chosen - 1].item() if chosen > 0 else 0.0)
            traced.append({
                "contexto": [show(t) for t in sequence[-6:]], "elegido": show(chosen), "id": chosen,
                "puntuacion_elegido": round(logits[chosen].item(), 4), "prob_elegido": round(probabilities[chosen].item(), 6),
                "azar": round(random_point, 6), "tramo": [round(low, 6), round(cumulative[chosen].item(), 6)],
                "top": [[show(i), round(p, 6), round(logits[i].item(), 4)] for p, i in zip(top.values.tolist(), top.indices.tolist())],
                "suma_exp": round(torch.exp(logits / TEMPERATURE).sum().item(), 3),
            })
            sequence.append(chosen)
        first_logits = trained(torch.tensor([prompt_ids]))[0, -1]
        slider_top = first_logits.topk(30)

    def write(model, temperature, max_tokens=100):
        new = generate(model, prompt_ids, max_tokens, temperature, end_of_text_id, torch.Generator().manual_seed(SEED))
        return prompt + tokenizer.decode(new)

    return {
        "comienzo": prompt, "ids_comienzo": prompt_ids, "paso_entrenado": last_step, "temperatura": TEMPERATURE, "semilla": SEED,
        "contexto_max": trained.context_length, "pasos": traced,
        "deslizador": [[show(i), round(v, 4), i] for v, i in zip(slider_top.values.tolist(), slider_top.indices.tolist())],
        "puntuaciones_todas": [round(v, 3) for v in first_logits.tolist()],  # las 10.000, para el control de temperatura
        "textos": {"sin_entrenar": write(untrained, TEMPERATURE), "entrenado": write(trained, TEMPERATURE),
                   "temperatura_0": write(trained, 0.0, 80), "temperatura_1_5": write(trained, 1.5, 60)},
    }


def print_factory(data: dict) -> None:
    print(f"COMIENZO: {data['comienzo']!r} → {data['ids_comienzo']} · modelo del paso {data['paso_entrenado']} · temperatura {data['temperatura']}")
    for number, step in enumerate(data["pasos"], start=1):
        print(f"\n━━ Palabra {number} · contexto «…{' '.join(step['contexto'])}»")
        for word, probability, score in step["top"]:
            print(f"   {word!r:12} puntuación {score:+.3f} → ÷{data['temperatura']} → softmax → {probability * 100:5.1f} %")
        print(f"   número al azar {step['azar']:.4f} → cae en el tramo [{step['tramo'][0]:.4f}, {step['tramo'][1]:.4f}) de {step['elegido']!r}"
              f" ({step['prob_elegido'] * 100:.1f} %) → se añade")
    print("\n━━ El cuento entero (misma semilla)")
    for label, text in data["textos"].items():
        print(f"   [{label}] {text!r}")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    run_dir = Path(arguments[0]) if arguments else ROOT / "runs" / "tiny"
    print_factory(compute(run_dir, arguments[1] if len(arguments) > 1 else PROMPT))
