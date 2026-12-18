"""La fábrica de top-k y top-p (TK-inferencia-3): qué palabras deja cada filtro.

`compute()` devuelve todo (lo usa scripts/visual_filtros.py).

Uso:  uv run python scripts/fabrica_filtros.py [carpeta_del_entrenamiento]
"""

import sys
from pathlib import Path

import torch

from llm.generate import END_OF_TEXT, load_trained_model
from llm.model.generation import filter_logits, generate
from llm.model.layers import softmax
from llm.tokenizer.gpt2_format import piece_to_visible_text

ROOT = Path(__file__).parent.parent
CONTEXT, TEMPERATURE, TOP_K, TOP_P, TRACED_TURNS = "Once upon a time, there was a little", 1.0, 5, 0.9, 30


def compute(run_dir: Path) -> dict:
    model, tokenizer, step = load_trained_model(run_dir, None)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[int(token_id)]).replace("Ġ", "␣").replace("Ċ", "⏎")
    end_of_text_id = tokenizer.id_by_piece[END_OF_TEXT.encode("utf-8")]

    # 1. Un paso con detalle.
    with torch.no_grad():
        logits = model(torch.tensor([tokenizer.encode(CONTEXT)]))[0, -1]
    scaled = logits / TEMPERATURE
    before = softmax(scaled, dim=-1)
    after_k = softmax(filter_logits(scaled, top_k=TOP_K), dim=-1)
    after_p = softmax(filter_logits(scaled, top_p=TOP_P), dim=-1)
    order = before.argsort(descending=True)[:15]
    detail = [{"palabra": show(i), "puntuacion": round(scaled[i].item(), 3), "antes": round(before[i].item(), 5),
               "top_k": round(after_k[i].item(), 5), "top_p": round(after_p[i].item(), 5),
               "acumulado": round(before[order[:rank + 1]].sum().item(), 5)} for rank, i in enumerate(order.tolist())]
    kept = {"top_k": int((after_k > 0).sum()), "top_p": int((after_p > 0).sum())}

    # 2. Cuántas palabras deja top-p en cada vuelta de un cuento (y top-k, siempre k).
    sequence, turns = tokenizer.encode("Once upon a time"), []
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(TRACED_TURNS):
            turn_logits = model(torch.tensor([sequence[-model.context_length:]]))[0, -1] / TEMPERATURE
            nucleus = int((filter_logits(turn_logits, top_p=TOP_P) > float("-inf")).sum())
            chosen = int(torch.searchsorted(softmax(filter_logits(turn_logits, top_p=TOP_P), dim=-1).cumsum(-1), torch.rand(1, generator=generator)))
            turns.append({"contexto_final": show(sequence[-1]), "nucleo": nucleus, "elegida": show(chosen),
                          "mejor": show(int(turn_logits.argmax())), "prob_mejor": round(softmax(turn_logits, dim=-1).max().item(), 4)})
            sequence.append(chosen)

    # 3. Cuentos con la misma semilla.
    prompt = tokenizer.encode("Once upon a time")
    def write(temperature, top_k=None, top_p=None):
        new = generate(model, prompt, 60, temperature, end_of_text_id, torch.Generator().manual_seed(0), top_k=top_k, top_p=top_p, use_cache=True)
        return "Once upon a time" + tokenizer.decode(new)
    stories = [{"ajustes": "temperatura 1,5", "texto": write(1.5)},
               {"ajustes": "temperatura 1,5 · top-k 40", "texto": write(1.5, top_k=40)},
               {"ajustes": "temperatura 1,5 · top-p 0,9", "texto": write(1.5, top_p=0.9)},
               {"ajustes": "temperatura 1,0 · top-p 0,9", "texto": write(1.0, top_p=0.9)},
               {"ajustes": "temperatura 1,0 · top-k 40 · top-p 0,9", "texto": write(1.0, top_k=40, top_p=0.9)}]
    return {"contexto": CONTEXT, "temperatura": TEMPERATURE, "top_k": TOP_K, "top_p": TOP_P, "paso": step,
            "detalle": detail, "quedan": kept, "vueltas": turns, "cuentos": stories, "vocab": len(tokenizer.vocab)}


def print_factory(data: dict) -> None:
    print(f"━━ Un paso: tras «{data['contexto']}» (temperatura {data['temperatura']})")
    print(f"   {'palabra':12} {'antes':>9} {'acumulado':>10} {'top-k ' + str(data['top_k']):>10} {'top-p ' + str(data['top_p']):>10}")
    for row in data["detalle"]:
        print(f"   {row['palabra']:12} {row['antes'] * 100:8.2f}% {row['acumulado'] * 100:9.1f}% {row['top_k'] * 100:9.2f}% {row['top_p'] * 100:9.2f}%")
    print(f"   quedan: top-k → {data['quedan']['top_k']} palabras · top-p → {data['quedan']['top_p']} palabras (de {data['vocab']:,})".replace(",", "."))
    print(f"\n━━ Vuelta a vuelta (top-p {data['top_p']}): cuántas palabras quedan en el núcleo")
    for i, turn in enumerate(data["vueltas"], start=1):
        print(f"   vuelta {i:2} · tras {turn['contexto_final']!r:12} · la favorita {turn['mejor']!r} tiene {turn['prob_mejor'] * 100:5.1f}% → núcleo de {turn['nucleo']:4} palabras → elige {turn['elegida']!r}")
    print("\n━━ Cuentos (misma semilla)")
    for story in data["cuentos"]:
        print(f"   [{story['ajustes']}] {story['texto']!r}")


if __name__ == "__main__":
    print_factory(compute(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "tiny"))
