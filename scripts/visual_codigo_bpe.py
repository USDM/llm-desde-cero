"""Genera docs/visual/codigo-bpe.html: el código de learn_merges_naive ejecutado línea a línea, animado.

La traza (qué línea se ejecuta y cómo quedan las variables) se produce con las funciones REALES de
src/llm/tokenizer/bpe.py sobre un texto de ejemplo, y se comprueba que las fusiones que salen son
exactamente las que devuelve learn_merges_naive.

Cada paso lleva, además del estado, dos resúmenes para avanzar más rápido:
  - «palabra»: en el último recuento de cada palabra, cuánto sumó cada una de sus parejas;
  - «ronda»: al reescribir las palabras, qué pareja ganó la ronda y en qué se convirtió.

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
LINES = {
    "def": "def learn_merges_naive", "words": "words = dict(word_frequencies)", "merges": "merges: list[Merge] = []",
    "for_round": "for _ in range(number_of_merges)", "counter": "pair_counts: Counter[Merge] = Counter()",
    "for_word": "        for word, frequency in words.items():", "for_pair": "for pair in adjacent_pairs(word)",
    "count": "pair_counts[pair] += frequency", "if_empty": "if not pair_counts", "best": "best_pair = pick_most_frequent_pair",
    "append": "merges.append(best_pair)", "rewrite": "words = {merge_pair_in_word", "return": "return merges",
}
PHASE = {"def": "Preparación", "words": "Preparación", "merges": "Preparación", "for_round": "Empieza la ronda", "counter": "Contando parejas",
         "for_word": "Contando parejas", "for_pair": "Contando parejas", "count": "Contando parejas", "if_empty": "Eligiendo la ganadora",
         "best": "Eligiendo la ganadora", "append": "Eligiendo la ganadora", "rewrite": "Fusionando", "return": "Terminado"}


def show(piece: bytes) -> str:
    return piece.decode("utf-8", errors="replace").replace(" ", "␣")


def pair_text(pair) -> str:
    return f"{show(pair[0])} {show(pair[1])}"


def veces(n: int) -> str:
    return f"{n} {'vez' if n == 1 else 'veces'}"


def trace() -> dict:
    code, first_line = fuente("src/llm/tokenizer/bpe.py", "learn_merges_naive")
    lines = code.split("\n")
    L = {}
    for name, fragment in LINES.items():
        hits = [i for i, line in enumerate(lines) if fragment in line]
        assert len(hits) == 1, (fragment, hits)
        L[name] = hits[0]

    word_frequencies = count_word_frequencies(TEXT, ["<|endoftext|>"])
    pretokens = pretokenize(TEXT)
    events = []

    def segment(pretoken: str, words) -> tuple:
        joined = pretoken.encode()
        return next(w for w in words if b"".join(w) == joined)

    def snapshot(kind, title, text, words, counts=None, merges=(), focus=None, **extra):
        events.append({
            "tipo": kind, "linea": L[kind], "fase": PHASE[kind], "titulo": title, "texto": text,
            "palabras": [[[show(p) for p in w], n] for w, n in words.items()],
            "conteo": [[[show(a), show(b)], n] for (a, b), n in sorted((counts or {}).items(), key=lambda kv: (-kv[1], kv[0]))],
            "fusiones": [[show(a), show(b), show(a + b)] for a, b in merges],
            "foco": focus or {},
            "texto_piezas": [[show(p) for p in segment(pt, words)] for pt in pretokens],
            **extra,
        })

    snapshot("def", "Empieza con las palabras ya contadas",
             f"El texto se partió en palabras (cada una con su espacio delante, «␣») y cada palabra en letras sueltas. Hay {len(word_frequencies)} palabras distintas; cada una sabe cuántas veces aparece.",
             word_frequencies)
    words = dict(word_frequencies)
    snapshot("words", "Copia las palabras", f"<code>words</code> es una copia de esas {len(words)} palabras, con sus veces. El programa la irá cambiando.", words)
    merges = []
    snapshot("merges", "Prepara la lista de fusiones", "<code>merges</code> guardará, en orden, las parejas que aprenda a juntar. Empieza vacía.", words)
    for round_number in range(1, ROUNDS + 1):
        ronda = {"ronda": round_number}
        snapshot("for_round", f"Empieza la ronda {round_number}", f"En cada ronda el programa aprende <b>una</b> fusión: la pareja de piezas vecinas que más se repite.", words, merges=merges, focus=ronda)
        counts = {}
        snapshot("counter", "Pone el recuento a cero", "<code>pair_counts</code> empieza vacío: ahora va a recorrer todas las palabras y contar sus parejas.", words, counts, merges, ronda)
        for word_index, (word, frequency) in enumerate(words.items()):
            name = "".join(show(p) for p in word)
            pieces = [show(p) for p in word]
            pairs = adjacent_pairs(word)
            base = {**ronda, "palabra": pieces, "indice_palabra": word_index, "frecuencia": frequency}
            snapshot("for_word", f"Lee la palabra «{name}»",
                     f"Aparece {veces(frequency)} en el texto y tiene {len(word)} piezas, así que tiene {len(pairs)} {'pareja vecina' if len(pairs) == 1 else 'parejas vecinas'} que contar.",
                     words, counts, merges, base)
            sums = []
            for index, pair in enumerate(pairs):
                key = [show(pair[0]), show(pair[1])]
                focus = {**base, "posicion": index, "pareja": key}
                snapshot("for_pair", f"Mira la pareja «{pair_text(pair)}»",
                         f"Es la pareja {index + 1} de {len(pairs)} de «{name}»: las piezas <b>{show(pair[0])}</b> y <b>{show(pair[1])}</b>, una al lado de la otra.",
                         words, counts, merges, focus)
                before = counts.get(pair, 0)
                counts[pair] = before + frequency
                sums.append(f"{pair_text(pair)} ({before} → {counts[pair]})")
                extra = {}
                if index == len(pairs) - 1:
                    extra["resumen_palabra"] = {
                        "titulo": f"Cuenta las parejas de «{name}»",
                        "texto": f"«{name}» aparece {veces(frequency)}, así que cada una de sus {len(pairs)} parejas suma {frequency}: " + ", ".join(sums) + "."}
                snapshot("count", f"Suma {frequency} a la pareja «{pair_text(pair)}»",
                         f"La palabra «{name}» aparece {veces(frequency)} en el texto, así que su pareja <b>{pair_text(pair)}</b> gana {frequency} {'punto' if frequency == 1 else 'puntos'}: pasa de {before} a {counts[pair]}.",
                         words, counts, merges, {**focus, "sumada": key, "antes": before}, **extra)
        snapshot("if_empty", "¿Queda algo por juntar?", f"Contó {len(counts)} parejas distintas, así que sigue. (Si no hubiera ninguna, todo serían ya piezas sueltas y pararía.)", words, counts, merges, ronda)
        best = pick_most_frequent_pair(counts)
        key = [show(best[0]), show(best[1])]
        ties = [pair_text(p) for p, n in counts.items() if n == counts[best] and p != best]
        tie_text = f" Empata con {', '.join(ties)}: en un empate gana la que va después comparando las letras, para que el resultado sea siempre el mismo." if ties else ""
        snapshot("best", f"Gana la pareja «{pair_text(best)}»", f"Es la que más se repite: {veces(counts[best])}.{tie_text}", words, counts, merges, {**ronda, "mejor": key})
        merges.append(best)
        new = show(best[0] + best[1])
        snapshot("append", f"Aprende la fusión {pair_text(best)} → {new}", f"La apunta en la lista: a partir de ahora, <b>{pair_text(best)}</b> juntas se escriben <b>{new}</b>. Es la fusión número {len(merges)}.", words, counts, merges, {**ronda, "mejor": key})
        before_words = words
        words = {merge_pair_in_word(word, best): frequency for word, frequency in words.items()}
        changed = sum(1 for a, b in zip(before_words, words) if a != b)
        snapshot("rewrite", f"Junta «{pair_text(best)}» en todo el texto",
                 f"Reescribe las palabras con la pareja ya unida: cambian {changed} de {len(words)}. Mira el texto de arriba: hay menos piezas.",
                 words, counts, merges, {**ronda, "mejor": key, "nueva": new},
                 resumen_ronda={"titulo": f"Ronda {round_number}: gana «{pair_text(best)}» → {new}",
                                "texto": f"Contó {len(counts)} parejas distintas en las {len(words)} palabras. La más repetida fue <b>{pair_text(best)}</b> ({veces(counts[best])}), así que ahora se escribe <b>{new}</b> en las {changed} palabras donde aparece."})
    snapshot("return", "Terminado: devuelve las fusiones", f"Tras {ROUNDS} rondas devuelve sus {len(merges)} fusiones, en orden. El tokenizador real hace lo mismo 9.743 veces con 22,5 MB de cuentos.", words, None, merges, {"nueva": new})

    assert merges == learn_merges_naive(word_frequencies, ROUNDS), "la traza no coincide con el código"
    return {"codigo": lines, "primera_linea": first_line, "archivo": "src/llm/tokenizer/bpe.py", "texto": TEXT, "eventos": events, "rondas": ROUNDS}


if __name__ == "__main__":
    data = trace()
    template = (ROOT / "scripts" / "plantillas" / "visual_codigo_bpe.html").read_text(encoding="utf-8")
    OUTPUT.write_text(template.replace("__DATOS__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"Escrito {OUTPUT} · {len(data['eventos'])} pasos · fusiones = las de learn_merges_naive ✓")
