"""2 · Tokenizer.apply_merges: una palabra, de bytes sueltos a piezas, con las fusiones aprendidas."""

from motor import Traza, barras, e, lista, piezas, vacio, vis

from llm.tokenizer import Tokenizer
from llm.tokenizer.bpe import adjacent_pairs, merge_pair_in_word, split_into_bytes

PALABRA = " Zuzanna"


def construir() -> Traza:
    tok = Tokenizer.from_dir("tokenizers/tinystories-10k")
    ver = lambda p: p.decode("utf-8", errors="replace")
    v = lambda p: vis(ver(p))
    t = Traza(slug="apply-merges", archivo="src/llm/tokenizer/tokenizer.py", funcion="Tokenizer.apply_merges",
              ceja="El tokenizador · paso a paso", titulo="Cómo se parte una palabra en piezas",
              intro_titulo="Pulsa «Siguiente» para ver cómo se tokeniza «␣Zuzanna»",
              intro_texto="La palabra entra como bytes sueltos. La función busca, entre las fusiones que el tokenizador aprendió (9.743), cuáles puede aplicar, y siempre aplica primero la que se aprendió antes.",
              efecto_titulo="La palabra, tal como la ve la función", leyenda=(("par", "la pareja que se fusiona"), ("fus", "piezas ya fusionadas")),
              paneles=(("Las parejas vecinas", "Las que están en la lista de fusiones, con su rango (cuanto más bajo, antes se aprendió)."),
                       ("La palabra, ronda a ronda", "Cómo va quedando después de cada fusión.")),
              modo_bloque="Fusión", modo_seccion="Ronda", secciones=("Ronda 1", "Ronda 2", "Ronda 3", "Ronda 4", "Final"),
              descripcion="Vas a ver cómo el tokenizador real parte una palabra que nunca vio entera.")
    word = split_into_bytes(PALABRA)
    historia = [[ver(p) for p in word]]
    fusionadas: set = set()

    def dibuja(w, marca=None):
        partes = [ver(p) for p in w]
        cls = []
        for i, p in enumerate(w):
            c = "fus" if len(p) > 1 else ""
            if marca and ((i < len(w) - 1 and (w[i], w[i + 1]) == marca) or (i > 0 and (w[i - 1], w[i]) == marca)):
                c = "par"
            cls.append(c)
        return piezas(partes, cls, peq=False)

    def parejas(w, conocidas=None, elegida=None):
        filas = []
        for a, b in adjacent_pairs(w):
            r = tok.merge_rank.get((a, b))
            filas.append({"etiqueta": piezas([ver(a), ver(b)], ["par"] * 2 if (a, b) == elegida else None),
                          "valor": 1 if r is None else 1 + (10000 - r) / 10000 * 9, "texto": "no aprendida" if r is None else f"rango {r:,}".replace(",", "."),
                          "cls": "gana" if (a, b) == elegida else ("" if r is not None else "pend")})
        return barras(filas, maximo=10) if filas else vacio("Una sola pieza: no hay parejas.")

    def hist(actual=None):
        return lista([{"html": piezas(h, ["fus" if len(x) > 1 else "" for x in h]), "n": f"{len(h)} piezas", "estado": "ahora" if k == len(historia) - 1 else "hecha"} for k, h in enumerate(historia)])

    def vars_(w, conocidas=None, elegida=None):
        return [("Palabra", "word", piezas([ver(p) for p in w])), ("Piezas", "len(word)", str(len(w))),
                ("Parejas aprendidas", "known_pairs", "" if conocidas is None else str(len(conocidas))),
                ("La más antigua", "earliest_learned_pair", "" if elegida is None else piezas([ver(elegida[0]), ver(elegida[1])], ["fus", "fus"]))]

    ronda = 0
    while True:
        sec = min(ronda, 4)
        t.paso("while len(word) > 1:", f"¿Queda más de una pieza? Sí, {len(word)}", f"La palabra tiene {len(word)} piezas, así que todavía se puede intentar juntar alguna.",
               fase="Buscando", seccion=sec, efecto=dibuja(word), vars=vars_(word), paneles=(parejas(word), hist()))
        if len(word) <= 1:
            break
        known = [p for p in adjacent_pairs(word) if p in tok.merge_rank]
        todas = adjacent_pairs(word)
        t.paso("known_pairs = [pair for pair", f"Busca sus parejas en la lista: {len(known)} de {len(todas)}",
               f"Mira las {len(todas)} parejas vecinas y se queda con las que el tokenizador aprendió: " + (", ".join(f"«{e(v(a))} {e(v(b))}»" for a, b in known) or "ninguna") + ".",
               fase="Buscando", seccion=sec, efecto=dibuja(word), vars=vars_(word, known), paneles=(parejas(word, known), hist()), cambia=(True, False))
        t.paso("if not known_pairs:", "¿Hay alguna?" + (" No: se para" if not known else " Sí: sigue"),
               "No queda ninguna pareja aprendida: la palabra no se puede juntar más." if not known else f"Hay {len(known)}, así que va a elegir una.",
               fase="Buscando", seccion=sec, efecto=dibuja(word), vars=vars_(word, known), paneles=(parejas(word, known), hist()))
        if not known:
            t.paso("break", "Se para", "Sale del bucle con la palabra tal como está.", fase="Final", seccion=4, efecto=dibuja(word), vars=vars_(word, known), paneles=(parejas(word, known), hist()))
            break
        best = min(known, key=tok.merge_rank.__getitem__)
        t.paso("earliest_learned_pair = min(", f"Elige la más antigua: «{v(best[0])} {v(best[1])}» (rango {tok.merge_rank[best]})",
               f"De las parejas aprendidas, la que se aprendió antes es la de rango más bajo: <b>{e(v(best[0]))} {e(v(best[1]))}</b>. Aplicarlas en el orden en que se aprendieron reproduce las piezas del entrenamiento.",
               fase="Eligiendo", seccion=sec, efecto=dibuja(word, best), vars=vars_(word, known, best), paneles=(parejas(word, known, best), hist()), cambia=(True, False))
        word = merge_pair_in_word(word, best)
        historia.append([ver(p) for p in word])
        t.paso("word = merge_pair_in_word(word, earliest_learned_pair)", f"Las junta: «{v(best[0] + best[1])}»",
               f"La pareja se convierte en una sola pieza. La palabra pasa a tener {len(word)} piezas.",
               fase="Fusionando", seccion=sec, para="seccion", efecto=dibuja(word), vars=vars_(word, known, best), paneles=(parejas(word), hist()), cambia=(True, True),
               resumen={"bloque": (f"Fusión {ronda + 1}: «{v(best[0])} {v(best[1])}» → «{v(best[0] + best[1])}»", f"De sus parejas aprendidas, la más antigua era {e(v(best[0]))} {e(v(best[1]))} (rango {tok.merge_rank[best]}). Ahora la palabra tiene {len(word)} piezas."),
                        "seccion": (f"Ronda {ronda + 1}: «{v(best[0])} {v(best[1])}» → «{v(best[0] + best[1])}»", f"Busca las parejas aprendidas, elige la de rango más bajo ({tok.merge_rank[best]}) y la junta. Quedan {len(word)} piezas.")})
        ronda += 1
    final = [ver(p) for p in word]
    t.paso("return word", f"Devuelve {len(word)} piezas", f"«Zuzanna» no estaba entera en el vocabulario: queda en <b>{len(word)}</b> piezas ({' · '.join(e(p) for p in final)}). Cada una se cambiará por su número.",
           fase="Final", seccion=4, para="seccion", efecto=dibuja(word), vars=vars_(word), paneles=(parejas(word), hist()))
    assert list(word) == list(tok.apply_merges(split_into_bytes(PALABRA))), "no coincide con Tokenizer.apply_merges"
    return t
