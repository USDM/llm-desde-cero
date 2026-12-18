"""Mide con calma cuánto acelera el KV cache: mismo proceso, calentamiento y mediana de varias tandas.

Uso:  uv run python scripts/medir_cache.py [carpeta_del_entrenamiento] [tokens] [tandas]
"""

import json
import statistics
import sys
import time
from pathlib import Path

import torch

from llm.generate import load_trained_model
from llm.model.generation import generate

if __name__ == "__main__":
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/tiny")
    new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    model, tokenizer, step = load_trained_model(run_dir, None)
    prompt = tokenizer.encode("Once upon a time")
    times = {"sin": [], "con": []}
    texts = {}
    generate(model, prompt, 10, 0.0, use_cache=True); generate(model, prompt, 10, 0.0, use_cache=False)  # calentar
    for _ in range(rounds):
        for label, use_cache in (("sin", False), ("con", True)):
            started_at = time.perf_counter()
            texts[label] = generate(model, prompt, new_tokens, 0.0, use_cache=use_cache)
            times[label].append(time.perf_counter() - started_at)
    # Con otros programas usando la CPU, el ruido solo puede hacer una tanda MÁS lenta: la mejor
    # tanda de cada modo es la medida más limpia. La mediana se da también, para ver el ruido.
    best = {label: min(values) for label, values in times.items()}
    median = {label: statistics.median(values) for label, values in times.items()}
    result = {"tokens": new_tokens, "tandas": rounds, "hilos": torch.get_num_threads(),
              "mejor_s": {k: round(v, 3) for k, v in best.items()}, "mediana_s": {k: round(v, 3) for k, v in median.items()},
              "tokens_por_s": {k: round(new_tokens / v, 1) for k, v in best.items()},
              "aceleracion": round(best["sin"] / best["con"], 2), "aceleracion_mediana": round(median["sin"] / median["con"], 2),
              "texto_identico": texts["sin"] == texts["con"],
              "todas_s": {k: [round(t, 2) for t in v] for k, v in times.items()}}
    print(json.dumps(result, ensure_ascii=False, indent=1))
