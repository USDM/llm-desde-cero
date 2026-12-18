"""Junta los números REALES que usa el libro (docs/libro/), llamando a las mismas fábricas que las páginas visuales.

Guarda todo en scripts/libro/datos.json (se regenera; no se edita a mano).

Uso:  uv run python scripts/libro/recoger_datos.py
"""

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
RUN = ROOT / "runs" / "tiny"
OUT = Path(__file__).parent / "datos.json"


def bpe_toy() -> dict:
    """Un entrenamiento de BPE de juguete, ronda a ronda, con el código real."""
    from llm.tokenizer.bpe import adjacent_pairs, count_word_frequencies, merge_pair_in_word, pick_most_frequent_pair
    text = "the cat sat on the mat. the cat ate the hat."
    words = count_word_frequencies(text, ["<|endoftext|>"])
    show = lambda piece: piece.decode("utf-8", errors="replace").replace(" ", "␣")
    rounds = []
    for _ in range(6):
        counts: dict = {}
        for word, frequency in words.items():
            for pair in adjacent_pairs(word):
                counts[pair] = counts.get(pair, 0) + frequency
        best = pick_most_frequent_pair(counts)
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        rounds.append({"ganadora": [show(best[0]), show(best[1])], "veces": counts[best],
                       "candidatas": [[show(a) + "+" + show(b), n] for (a, b), n in top]})
        words = {merge_pair_in_word(word, best): frequency for word, frequency in words.items()}
    return {"texto": text, "rondas": rounds, "palabras_finales": [["".join(show(p) for p in w), [show(p) for p in w], n] for w, n in words.items()]}


def main() -> None:
    data, started = {}, time.time()
    def step(name, function):
        t = time.time(); data[name] = function(); print(f"  {name}: {time.time() - t:.0f} s", flush=True)

    import fabrica_evaluar, fabrica_filtros, fabrica_generar, fabrica_global, fabrica_gpu, fabrica_herramientas, fabrica_modelo, fabrica_optimizacion
    import fabrica_entrenamiento_modelo, visual_atencion
    from fabrica_datos import compute as datos_compute
    step("bpe", bpe_toy)
    step("global", fabrica_global.compute)
    step("modelo", lambda: fabrica_modelo.compute(fabrica_modelo.EXAMPLE_TEXT, fabrica_modelo.MINI_CONFIG))
    step("atencion", lambda: visual_atencion.export("Once upon a time"))
    step("optimizacion", lambda: fabrica_optimizacion.compute("Once upon a time, there was a little girl named Lily."))
    step("entrenamiento", lambda: fabrica_entrenamiento_modelo.compute(RUN))
    step("generar", lambda: fabrica_generar.compute(RUN))
    step("filtros", lambda: fabrica_filtros.compute(RUN))
    step("evaluar", lambda: fabrica_evaluar.compute(RUN))
    step("gpu", fabrica_gpu.compute)
    step("datos_full", datos_compute)
    step("herramientas", fabrica_herramientas.compute)
    data["metrics"] = [json.loads(line) for line in (RUN / "metrics.jsonl").read_text().splitlines()]
    data["run"] = json.loads((RUN / "run.json").read_text())
    data["cache"] = {"posiciones_sin": 7620, "posiciones_con": 123, "veces_menos": 62, "rango": "entre 2,0× y 3,8×",
                     "mejor_tanda": 2.62, "mediana": 2.53, "nota": "medido en esta CPU compartida (PR #32)"}
    data["ln10000"] = math.log(10000)
    OUT.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Escrito {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) en {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
