"""La fábrica del KV cache (TK-inferencia-2): qué se calcula sin caché y con caché, vuelta a vuelta.

`compute()` devuelve todo (lo usa scripts/visual_cache.py).

Uso:  uv run python scripts/fabrica_cache.py [carpeta_del_entrenamiento]
"""

import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from llm.generate import load_trained_model
from einops import rearrange

from llm.model.generation import choose_next_token, generate
from llm.model.layers import softmax
from llm.model.transformer import GenerationCache
from llm.tokenizer.gpt2_format import piece_to_visible_text

ROOT = Path(__file__).parent.parent
PROMPT, TRACED_STEPS, NEW_TOKENS = "Once upon a time", 6, 120


def compute(run_dir: Path) -> dict:
    model, tokenizer, step = load_trained_model(run_dir, None)
    show = lambda token_id: piece_to_visible_text(tokenizer.vocab[int(token_id)]).replace("Ġ", "␣").replace("Ċ", "⏎")
    prompt = tokenizer.encode(PROMPT)
    context_length = model.context_length

    # Vuelta a vuelta: sin caché entra todo el texto; con caché, solo la palabra nueva.
    traced, sequence, cache = [], list(prompt), GenerationCache(model.config)
    with torch.no_grad():
        cached_logits = model(torch.tensor([sequence]), cache=cache)[0, -1]
        for turn in range(TRACED_STEPS):
            full_logits = model(torch.tensor([sequence]))[0, -1]
            next_token = choose_next_token(full_logits, 0.0)
            keys = cache.layers[0].keys
            traced.append({
                "vuelta": turn + 1, "entra_sin_cache": [show(t) for t in sequence], "entra_con_cache": [show(t) for t in (sequence if turn == 0 else sequence[-1:])],
                "posiciones_con_cache": list(range(len(sequence))) if turn == 0 else [len(sequence) - 1],
                "longitud_cache": cache.length, "forma_claves_bloque0": list(keys.shape),
                "diferencia_maxima": float((cached_logits - full_logits).abs().max()), "elegido": show(next_token),
            })
            sequence.append(next_token)
            cached_logits = model(torch.tensor([[next_token]]), cache=cache)[0, -1]
        query_shape = [1, model.config.num_heads, 1, model.config.d_model // model.config.num_heads]

    # Cuánto trabajo: posiciones que pasan por el modelo para 120 tokens nuevos.
    lengths = [min(len(prompt) + i, context_length) for i in range(NEW_TOKENS)]
    work_without = sum(lengths)
    work_with = len(prompt) + (NEW_TOKENS - 1)

    # La ventana: con 160 tokens nuevos, ¿en qué vuelta deja de usarse la caché?
    switch_turn = context_length - len(prompt) + 1

    # Preguntas frecuentes: K y V de «time» en cada bloque, y cómo las usa la palabra nueva.
    faq_ids = tokenizer.encode(PROMPT + ",")
    faq_cache = GenerationCache(model.config)
    with torch.no_grad():
        model(torch.tensor([faq_ids[:-1]]), cache=faq_cache)
        per_block = [{"K": [round(v, 2) for v in layer.keys[0, 0, -1, :4].tolist()], "V": [round(v, 2) for v in layer.values[0, 0, -1, :4].tolist()]} for layer in faq_cache.layers]
        block = model.layers[0]
        new_input = block.attention_norm(model.token_embeddings(torch.tensor([[faq_ids[-1]]])))
        query = block.attention.rope(rearrange(block.attention.q_proj(new_input), "b s (h d) -> b h s d", h=model.config.num_heads),
                                     torch.tensor([len(faq_ids) - 1]))[0, 0, 0]
        model(torch.tensor([[faq_ids[-1]]]), cache=faq_cache)
        keys, values = faq_cache.layers[0].keys[0, 0], faq_cache.layers[0].values[0, 0]
        head_dim = model.config.d_model // model.config.num_heads
        scores = keys @ query / math.sqrt(head_dim)
        weights = softmax(scores, dim=-1)
        mixed = weights @ values
    faq = {"palabras": [show(t) for t in faq_ids], "por_bloque": per_block, "q": [round(v, 2) for v in query[:4].tolist()],
           "filas": [{"K": [round(v, 2) for v in keys[i, :4].tolist()], "V": [round(v, 2) for v in values[i, :4].tolist()],
                      "puntuacion": round(scores[i].item(), 3), "peso": round(weights[i].item(), 4)} for i in range(len(faq_ids))],
           "mezcla": [round(v, 3) for v in mixed[:4].tolist()]}

    benchmark = json.loads(subprocess.run([sys.executable, str(ROOT / "scripts" / "medir_cache.py"), str(run_dir), str(NEW_TOKENS), "9"],
                                          capture_output=True, text=True, check=True).stdout)
    return {
        "comienzo": PROMPT, "ids": prompt, "paso": step, "contexto": context_length, "config": model.config.__dict__,
        "vueltas": traced, "forma_consulta_nueva": query_shape, "nuevos": NEW_TOKENS,
        "trabajo_sin": work_without, "trabajo_con": work_with, "vuelta_cambio": switch_turn, "medida": benchmark,
        # Repetido a mano el 2026-12-18 con otros servicios usando la CPU: la mejora varía con la carga.
        "faq": faq,
        "rango_observado": "entre 2,0× y 3,8× (mejor tanda de 9, en 4 mediciones distintas)",
    }


def print_factory(data: dict) -> None:
    print(f"COMIENZO {data['comienzo']!r} → {data['ids']} · modelo del paso {data['paso']} · contexto {data['contexto']}")
    for turn in data["vueltas"]:
        print(f"\n━━ Vuelta {turn['vuelta']} (elige {turn['elegido']!r})")
        print(f"   sin caché entra:  {' '.join(turn['entra_sin_cache'])}   ({len(turn['entra_sin_cache'])} posiciones)")
        print(f"   con caché entra:  {' '.join(turn['entra_con_cache'])}   (posición {turn['posiciones_con_cache']})")
        print(f"   caché del bloque 0 (ya con la palabra nueva): claves {turn['forma_claves_bloque0']} · diferencia máxima de puntuaciones {turn['diferencia_maxima']:.1e}")
    print(f"\n━━ Trabajo para {data['nuevos']} tokens nuevos (posiciones que pasan por el modelo)")
    print(f"   sin caché: {data['trabajo_sin']:,} · con caché: {data['trabajo_con']:,} → {data['trabajo_sin'] / data['trabajo_con']:.0f} veces menos".replace(",", "."))
    print(f"\n━━ La ventana: con {data['contexto']} de contexto y {len(data['ids'])} de comienzo, la caché se usa hasta la vuelta {data['vuelta_cambio']}; después, como sin caché")
    m = data["medida"]
    print(f"\n━━ Medido ({m['tandas']} tandas alternadas, {m['hilos']} hilos, con otros programas usando la CPU)")
    print(f"   mejor tanda: sin {m['mejor_s']['sin']} s ({m['tokens_por_s']['sin']} tokens/s) · con {m['mejor_s']['con']} s ({m['tokens_por_s']['con']} tokens/s) → {m['aceleracion']}×")
    print(f"   mediana:     sin {m['mediana_s']['sin']} s · con {m['mediana_s']['con']} s → {m['aceleracion_mediana']}× · ¿texto idéntico? {m['texto_identico']}")
    print(f"   rango observado en otras mediciones: {data['rango_observado']}")


if __name__ == "__main__":
    print_factory(compute(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "tiny"))
