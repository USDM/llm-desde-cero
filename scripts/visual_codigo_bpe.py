"""Genera docs/visual/codigo-bpe.html: el código de learn_merges_naive ejecutado línea a línea, animado.

La traza (qué línea se ejecuta y cómo quedan las variables) se produce con las funciones REALES de
src/llm/tokenizer/bpe.py sobre un texto de ejemplo, y se comprueba que las fusiones que salen son
exactamente las que devuelve learn_merges_naive.

Uso:  uv run python scripts/visual_codigo_bpe.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "libro"))
from componentes import fuente  # noqa: E402

from llm.tokenizer.bpe import (  # noqa: E402
    adjacent_pairs, count_word_frequencies, learn_merges_naive, merge_pair_in_word, pick_most_frequent_pair, pretokenize)

TEXT = "the cat sat on the mat. the cat ate the hat."
ROUNDS = 4
OUTPUT = ROOT / "docs" / "visual" / "codigo-bpe.html"


def show(piece: bytes) -> str:
    return piece.decode("utf-8", errors="replace").replace(" ", "␣")


def line_of(code_lines: list[str], fragment: str) -> int:
    hits = [i for i, line in enumerate(code_lines) if fragment in line]
    assert len(hits) == 1, (fragment, hits)
    return hits[0]


def trace() -> dict:
    code, first_line = fuente("src/llm/tokenizer/bpe.py", "learn_merges_naive")
    lines = code.split("\n")
    L = {name: line_of(lines, fragment) for name, fragment in {
        "def": "def learn_merges_naive", "words": "words = dict(word_frequencies)", "merges": "merges: list[Merge] = []",
        "for_round": "for _ in range(number_of_merges)", "counter": "pair_counts: Counter[Merge] = Counter()",
        "for_word": "        for word, frequency in words.items():", "for_pair": "for pair in adjacent_pairs(word)",
        "count": "pair_counts[pair] += frequency", "if_empty": "if not pair_counts", "best": "best_pair = pick_most_frequent_pair",
        "append": "merges.append(best_pair)", "rewrite": "words = {merge_pair_in_word", "return": "return merges"}.items()}

    word_frequencies = count_word_frequencies(TEXT, ["<|endoftext|>"])
    pretokens = pretokenize(TEXT)
    events = []

    def snapshot(line, title, text, words, counts=None, merges=(), focus=None):
        events.append({
            "linea": L[line], "titulo": title, "texto": text,
            "palabras": [[[show(p) for p in w], n] for w, n in words.items()],
            "conteo": [[show(a) + "+" + show(b), n] for (a, b), n in sorted((counts or {}).items(), key=lambda kv: (-kv[1], kv[0]))],
            "fusiones": [[show(a), show(b), show(a + b)] for a, b in merges],
            "foco": focus or {},
            # Cómo queda el texto entero con las piezas actuales (el efecto):
            "texto_piezas": [[show(p) for p in segment(pt, words)] for pt in pretokens],
        })

    def segment(pretoken: str, words) -> tuple:
        target = tuple(bytes([b]) for b in pretoken.encode())
        joined = b"".join(target)
        return next(w for w in words if b"".join(w) == joined)

    snapshot("def", "Entrada", "Empezamos con las palabras del texto ya contadas y partidas en bytes sueltos (eso lo hizo <code>count_word_frequencies</code>). Cada palabra lleva su espacio delante (␣).", word_frequencies)
    words = dict(word_frequencies)
    snapshot("words", "Copiar las palabras", f"<code>words</code> es una copia: {len(words)} palabras distintas, cada una con cuántas veces aparece.", words)
    merges = []
    snapshot("merges", "Lista de fusiones vacía", "<code>merges</code> guardará las fusiones aprendidas, en orden. Ahora está vacía.", words)
    for round_number in range(ROUNDS):
        snapshot("for_round", f"Ronda {round_number + 1} de {ROUNDS}", f"Empieza la ronda {round_number + 1}. En cada ronda se aprende UNA fusión.", words, merges=merges, focus={"ronda": round_number + 1})
        counts = {}
        snapshot("counter", "Contador vacío", "<code>pair_counts</code> empieza vacío: vamos a contar todas las parejas vecinas de todas las palabras.", words, counts, merges, {"ronda": round_number + 1})
        for word, frequency in words.items():
            name = "".join(show(p) for p in word)
            snapshot("for_word", f"Palabra «{name}»", f"Miramos la palabra «{name}», que aparece {frequency} {'vez' if frequency == 1 else 'veces'} en el texto.", words, counts, merges,
                     {"ronda": round_number + 1, "palabra": [show(p) for p in word], "frecuencia": frequency})
            for index, pair in enumerate(adjacent_pairs(word)):
                key = show(pair[0]) + "+" + show(pair[1])
                snapshot("for_pair", f"Mirar la pareja {key}", f"Pareja vecina número {index + 1} de «{name}»: <b>{key}</b>.", words, counts, merges,
                         {"ronda": round_number + 1, "palabra": [show(p) for p in word], "frecuencia": frequency, "posicion": index, "pareja": key})
                counts[pair] = counts.get(pair, 0) + frequency
                snapshot("count", f"Contar {key}: van {counts[pair]}", f"Sumamos la frecuencia de la palabra ({frequency}) al contador de <b>{key}</b>: ahora vale <b>{counts[pair]}</b>.", words, counts, merges,
                         {"ronda": round_number + 1, "palabra": [show(p) for p in word], "frecuencia": frequency, "posicion": index, "pareja": key, "sumada": key})
        snapshot("if_empty", "¿Queda algo que contar?", f"Hay {len(counts)} parejas distintas: seguimos (si no hubiera ninguna, todas las palabras serían ya una sola pieza y se pararía).", words, counts, merges, {"ronda": round_number + 1})
        best = pick_most_frequent_pair(counts)
        key = show(best[0]) + "+" + show(best[1])
        ties = [show(a) + "+" + show(b) for (a, b), n in counts.items() if n == counts[best] and (a, b) != best]
        tie_text = f" Empata con {', '.join(ties)}: gana la mayor comparando los bytes, para que el resultado sea siempre el mismo." if ties else ""
        snapshot("best", f"La más frecuente: {key}", f"La pareja que más aparece es <b>{key}</b> ({counts[best]} veces).{tie_text}", words, counts, merges, {"ronda": round_number + 1, "mejor": key})
        merges.append(best)
        snapshot("append", f"Fusión {len(merges)}: {key} → {show(best[0] + best[1])}", f"Se apunta la fusión: a partir de ahora <b>{key}</b> se escribe <b>{show(best[0] + best[1])}</b> (rango {len(merges) - 1}).", words, counts, merges, {"ronda": round_number + 1, "mejor": key})
        before = words
        words = {merge_pair_in_word(word, best): frequency for word, frequency in words.items()}
        changed = [["".join(show(p) for p in w)] for w, w2 in zip(before, words) if w != w2]
        snapshot("rewrite", "Rehacer las palabras", f"Cada palabra se reescribe con <b>{key}</b> ya fusionada ({len(changed)} palabras cambian). Mira el texto de arriba: hay menos piezas.", words, counts, merges,
                 {"ronda": round_number + 1, "mejor": key, "nueva": show(best[0] + best[1])})
    snapshot("return", "Fin", f"Después de {ROUNDS} rondas, la función devuelve las {len(merges)} fusiones en orden. El tokenizador real hace lo mismo 9.743 veces con 22,5 MB de cuentos.", words, None, merges, {"nueva": show(merges[-1][0] + merges[-1][1])})

    assert merges == learn_merges_naive(word_frequencies, ROUNDS), "la traza no coincide con el código"
    return {"codigo": lines, "primera_linea": first_line, "archivo": "src/llm/tokenizer/bpe.py", "texto": TEXT, "eventos": events, "rondas": ROUNDS}


if __name__ == "__main__":
    data = trace()
    template = (ROOT / "scripts" / "plantillas" / "visual_codigo_bpe.html").read_text(encoding="utf-8")
    OUTPUT.write_text(template.replace("__DATOS__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"Escrito {OUTPUT} · {len(data['eventos'])} pasos · fusiones = las de learn_merges_naive ✓")
