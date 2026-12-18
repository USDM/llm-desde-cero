"""La fábrica de la evaluación (TK-inferencia-4): perplejidad y examen, paso a paso.

`compute()` devuelve todo (lo usa scripts/visual_evaluar.py). Lee la tabla de
runs/tiny/evaluation.json (genérala con `uv run python -m llm.evaluate --run runs/tiny`).

Uso:  uv run python scripts/fabrica_evaluar.py [carpeta_del_entrenamiento]
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from llm.evaluation import build_cloze_exam, perplexity
from llm.generate import load_trained_model
from llm.model.layers import softmax
from llm.tokenizer.gpt2_format import piece_to_visible_text
from llm.training.data import load_tokens
from llm.training.loss import cross_entropy

ROOT = Path(__file__).parent.parent
SHOWN_WINDOWS, SHOWN_QUESTIONS = 6, 8


def compute(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    validation = load_tokens(Path(run["data"]) / "val.npy")
    untrained, tokenizer, _ = load_trained_model(run_dir, 0)
    trained, _, last_step = load_trained_model(run_dir, None)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[int(token_id)]).replace("Ġ", " ").replace("Ċ", "⏎")
    context_length = trained.context_length

    # 1. Perplejidad: pérdida de las primeras ventanas, una a una.
    windows = []
    with torch.no_grad():
        for index in range(SHOWN_WINDOWS):
            chunk = torch.from_numpy(validation[index * context_length: (index + 1) * context_length + 1].astype(np.int64))
            windows.append({"ventana": index, "inicio": index * context_length, "texto": tokenizer.decode(chunk[:24].tolist()),
                            "perdida_0": round(cross_entropy(untrained(chunk[None, :-1]), chunk[None, 1:]).item(), 4),
                            "perdida_ultimo": round(cross_entropy(trained(chunk[None, :-1]), chunk[None, 1:]).item(), 4)})
        # Dentro de la ventana 0: la probabilidad que el modelo dio a la palabra correcta, posición a posición.
        chunk = torch.from_numpy(validation[: context_length + 1].astype(np.int64))
        probabilities = softmax(trained(chunk[None, :-1])[0], dim=-1)
        positions = [{"tras": show(chunk[i]), "correcta": show(chunk[i + 1]), "p": round(probabilities[i, chunk[i + 1]].item(), 4),
                      "menos_log": round(-math.log(probabilities[i, chunk[i + 1]].item()), 4)} for i in range(context_length)]
    loss, value = perplexity(trained, validation)

    # 2. Examen: algunas preguntas, con las 5 favoritas antes y después.
    exam = build_cloze_exam(validation, tokenizer)
    questions = []
    with torch.no_grad():
        for question in exam[:SHOWN_QUESTIONS]:
            entry = {"contexto": tokenizer.decode(question["context"]), "respuesta": show(question["answer"])}
            for label, model in (("antes", untrained), ("despues", trained)):
                probabilities = softmax(model(torch.tensor([question["context"]]))[0, -1], dim=-1)
                top = probabilities.topk(5)
                entry[label] = [[show(i), round(p, 4)] for p, i in zip(top.values.tolist(), top.indices.tolist())]
                entry[f"acierto_{label}"] = "top-1" if top.indices[0] == question["answer"] else ("top-5" if question["answer"] in top.indices else "fallo")
            questions.append(entry)

    table = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8")) if (run_dir / "evaluation.json").exists() else None
    return {"paso": last_step, "contexto": context_length, "ventanas_total": min(512, (len(validation) - 1) // context_length),
            "ventanas": windows, "posiciones": positions, "perdida": round(loss, 4), "perplejidad": round(value, 2), "e_perdida": round(math.exp(loss), 2),
            "preguntas": questions, "n_preguntas": len(exam), "tabla": table, "vocab": len(tokenizer.vocab)}


def print_factory(data: dict) -> None:
    print(f"━━ Perplejidad (modelo del paso {data['paso']}): pérdida de cada ventana de {data['contexto']} tokens de validación")
    for window in data["ventanas"]:
        print(f"   ventana {window['ventana']} (tokens {window['inicio']}–{window['inicio'] + data['contexto']}) «{window['texto'][:50]}…» "
              f"pérdida paso 0 = {window['perdida_0']:.3f} · paso {data['paso']} = {window['perdida_ultimo']:.3f}")
    print("   dentro de la ventana 0, posición a posición (modelo del último paso):")
    for position in data["posiciones"][:10]:
        print(f"      tras {position['tras']!r:>10} la correcta era {position['correcta']!r:>10}: p = {position['p']:.4f} → −ln p = {position['menos_log']:.3f}")
    mean_zero = sum(x["menos_log"] for x in data["posiciones"]) / len(data["posiciones"])
    print(f"      … media de las {len(data['posiciones'])} posiciones = {mean_zero:.3f} (la pérdida de la ventana 0)")
    print(f"   … media de las {data['ventanas_total']} ventanas = {data['perdida']} → perplejidad = e^{data['perdida']} = {data['perplejidad']}")
    print(f"\n━━ Examen ({data['n_preguntas']} preguntas): las primeras {len(data['preguntas'])}")
    for q in data["preguntas"]:
        print(f"   «…{q['contexto'][-60:]}» ___ → respuesta: {q['respuesta']!r}")
        print(f"      paso 0:   {', '.join(w for w, _ in q['antes'])} → {q['acierto_antes']}")
        print(f"      paso {data['paso']}: {', '.join(f'{w} {p * 100:.0f}%' for w, p in q['despues'])} → {q['acierto_despues']}")
    if data["tabla"]:
        print("\n━━ La tabla de llm.evaluate")
        for row in data["tabla"]["results"]:
            print(f"   paso {row['step']:>4} · pérdida {row['loss']:.4f} · perplejidad {row['perplexity']:>9.1f} · top-1 {row['top1']:.0%} · top-5 {row['top5']:.0%} · {row['seconds']} s")


if __name__ == "__main__":
    print_factory(compute(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "tiny"))
