"""La capa «Con detalle» de cada bloque de docs/visual/global.html.

Mismos apartados y en el mismo orden en todos los bloques:
  1. Formas · 2. Fórmula · 3. Un ejemplo a mano · 4. Con tus números · 5. Símbolos · 6. En el código
En las estaciones 1–3 no hay fórmula que desarrollar: llevan Formas, Con tus números y Código.

Los números salen de scripts/fabrica_detalle.py (reales, comprobados contra el código; de juguete,
comprobados con la calculadora). Aquí solo se escriben.
"""

import math

from contenido_global import E, nf, termino, vis

ORDEN = [("formas", "Formas"), ("formula", "Fórmula"), ("juguete", "Un ejemplo a mano"),
         ("numeros", "Con tus números"), ("simbolos", "Símbolos"), ("codigo", "En el código")]


# ───────────────────────────── formato ─────────────────────────────
def n(x, d=2):
    """Número con coma decimal y signo menos tipográfico."""
    return nf(x, d).replace("-", "−")


def vec(xs, d=3, mas=True):
    return "[" + ", ".join(n(x, d) for x in xs) + (", …]" if mas else "]")


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def ci(x, d=3):
    """Notación científica legible: 3,040 · 10⁻³."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    return f"{n(x / 10 ** e, d)} · 10{str(e).translate(SUP)}"


def pz(t):
    return f'<span class="pz">{E(vis(t))}</span>'


def m(texto):
    """Fórmula en tipografía matemática."""
    return f'<span class="mat">{texto}</span>'


def sub(x):
    return f"<sub>{x}</sub>"


def sup(x):
    return f"<sup>{x}</sup>"


# ───────────────────────────── piezas de la capa ─────────────────────────────
def formas(cajas, aprende):
    html = '<div class="formas">'
    for k, (tam, frase) in enumerate(cajas):
        if k:
            html += '<span class="fflecha">→</span>'
        html += f'<div class="fcaja"><b>{tam}</b><span>{frase}</span></div>'
    return html + f'</div><p class="aprende"><b>Lo que se aprende aquí:</b> {aprende}</p>'


def formula(lineas):
    html = '<div class="flineas">'
    for k, (expr, frase) in enumerate(lineas, 1):
        html += f'<div class="flin"><span class="fn">{k}</span><span class="fx">{expr}</span><span class="ft">{frase}</span></div>'
    return html + "</div>"


def juguete(cols, filas, final=None, puente="", esquina=""):
    """filas: (número de línea o None, rótulo, [celdas], clase)."""
    html = '<div class="jtabla"><table>'
    if cols:
        html += f'<tr><th class="esq">{esquina}</th>' + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
    for num, rot, celdas, cls in filas:
        nn = f'<span class="fn">{num}</span>' if num else '<span class="fn vacio"></span>'
        html += f'<tr class="{cls}"><td class="rot">{nn}{rot}</td>' + "".join(f"<td>{c}</td>" for c in celdas) + "</tr>"
    if final:
        html += f'<tr class="final"><td class="rot"><span class="fn vacio"></span>{final[0]}</td><td colspan="{max(1, len(cols))}">{final[1]}</td></tr>'
    html += "</table></div>"
    return html + (f'<p class="puente">{puente}</p>' if puente else "")


def numeros(items, extra=""):
    html = '<div class="nitems">' + "".join(f'<div class="nitem"><b>{t}</b> {x}</div>' for t, x in items) + "</div>"
    return html + extra


def tabla(cols, filas, marca=None):
    html = '<div class="jtabla"><table class="ntabla"><tr><th></th>' + "".join(f'<th class="{"marca" if k == marca else ""}">{c}</th>' for k, c in enumerate(cols)) + "</tr>"
    for rot, celdas in filas:
        html += f'<tr><td class="rot">{rot}</td>' + "".join(f'<td class="{"marca" if k == marca else ""}">{c}</td>' for k, c in enumerate(celdas)) + "</tr>"
    return html + "</table></div>"


def simbolos(lista):
    return '<div class="sims">' + "".join(f'<div class="sim"><span class="sk">{s}</span><span>{t}</span></div>' for s, t in lista) + "</div>"


def codigo(archivos, funciones, paginas=()):
    chips = "".join(f'<code class="chip">{E(a)}</code>' for a in archivos) + "".join(f'<code class="chip f">{E(f)}</code>' for f in funciones)
    pags = (' <span class="pag">Línea a línea: ' + " · ".join(f'<a href="{h}">{E(t)}</a>' for h, t in paginas) + "</span>") if paginas else ""
    return f'<div class="chips">{chips}</div>{pags}'


def capa(titulo, secciones, subt=None):
    """secciones: {clave: html}; subt: {clave: subtítulo}. Se respeta ORDEN y se omite lo que no haya."""
    subt = subt or {}
    presentes = [(k, t) for k, t in ORDEN if secciones.get(k)]
    indice = " · ".join(t if k != "juguete" else "Ejemplo a mano" for k, t in presentes)
    html = f'<div class="capa-cab"><span class="pill">Con detalle</span><span class="ct">{titulo}</span><span class="idx">{indice}</span></div>'
    for k, t in presentes:
        rot = '<span class="pill jug">Números de juguete</span>' if k == "juguete" else ""
        html += f'<section class="csec s-{k}"><h4>{t}{rot}<span class="sub">{subt.get(k, "")}</span></h4>{secciones[k]}</section>'
    return html


T_ = termino  # alias corto para los símbolos


# ───────────────────────────── las capas ─────────────────────────────
def capas(d, J, R):
    tk, M, EN, G, ev = d["tokenizador"], d["modelo"], d["entrenamiento"], d["generar"], d["evaluar"]
    T, ids = d["tokens"], d["ids"]
    girl, named = T.index(" girl"), T.index(" named")
    out = {}

    # ── 1a ──
    assert 256 + len(tk["especiales"]) + tk["fusiones"] == tk["vocab"]
    pf, uf = tk["primeras_fusiones"], tk["ultimas_fusiones"]
    out["aprender-fusiones"] = capa("El tokenizador por dentro", {
        "formas": formas([(f"{nf(tk['cuentos'])} cuentos", f"{n(tk['corpus_bytes'] / 1e6, 1)} millones de bytes: una lista larguísima de números del 0 al 255."),
                          ("parejas vecinas", "Se cuentan todas las parejas de piezas que van juntas, palabra por palabra."),
                          ("1 fusión", "La pareja más repetida se convierte en una pieza nueva, y se vuelve a contar."),
                          (f"{nf(tk['fusiones'])} fusiones", "Se repite hasta llenar el vocabulario."),
                          (f"{nf(tk['vocab'])} piezas", f"256 bytes + {len(tk['especiales'])} marca de fin de cuento + {nf(tk['fusiones'])} fusiones.")],
                         f"la lista ordenada de {nf(tk['fusiones'])} fusiones. No hay ningún número que ajustar: solo contar."),
        "numeros": numeros([("Vocabulario:", f"256 + 1 + {nf(tk['fusiones'])} = <b>{nf(tk['vocab'])}</b> piezas."),
                            ("Corpus:", f"{nf(tk['corpus_bytes'])} bytes de {nf(tk['cuentos'])} cuentos."),
                            ("Las tres primeras:", " · ".join(f"{pz(a)} + {pz(b)} → {pz(c)} (rango {i})" for i, (a, b, c) in enumerate(pf[:3]))),
                            ("La última:", f"{pz(uf[-1][0])} + {pz(uf[-1][1])} → {pz(uf[-1][2])} (rango {nf(tk['fusiones'] - 1)})")]),
        "codigo": codigo(["src/llm/tokenizer/bpe.py"], ["train_bpe", "count_word_frequencies", "learn_merges", "pick_most_frequent_pair", "build_vocab"],
                         [("codigo-bpe.html", "aprender las fusiones")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños."})

    # ── 1b ──
    Rt = R["tokenizador"]
    con_espacio = sum(1 for p in tk["pretokens"] if p.startswith(" "))
    out["cortar"] = capa("Cortar en palabras, por dentro", {
        "formas": formas([(f"{tk['bytes_texto']} letras", "El texto de ejemplo: 154 bytes."),
                          ("1 regla fija", "Una expresión regular, la misma de GPT-2."),
                          (f"{len(tk['pretokens'])} palabras", f"{con_espacio} con su espacio delante, {len(tk['pretokens']) - con_espacio} sin él (la primera y los signos).")],
                         "nada: la regla está escrita a mano y no cambia."),
        "numeros": numeros([("La regla:", f'<code class="re">{E(Rt["patron"])}</code>'),
                            ("Se lee así, de izquierda a derecha:", "terminaciones como «’s» o «’ll» · una palabra con su espacio opcional delante · un número · signos · espacios sobrantes. "
                             "Cada trozo del texto encaja en la primera que pueda."),
                            ("Resultado:", " ".join(pz(p) for p in tk["pretokens"][:9]) + " …")]),
        "codigo": codigo(["src/llm/tokenizer/bpe.py"], ["pretokenize", "split_on_special_tokens"]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños."})

    # ── 1c ──
    zz = tk["trazas"][" Zuzanna"]
    gg = tk["trazas"][" girl"]
    out["pegar"] = capa("Pegar letras, por dentro", {
        "formas": formas([(f"{len(tk['pretokens'])} palabras", f"En {tk['bytes_texto']} letras sueltas (bytes)."),
                          (f"{nf(tk['fusiones'])} fusiones", "Las del paso 1a, ordenadas por rango."),
                          (f"{len(T)} piezas", f"{Rt['una_pieza']} palabras acaban en una sola pieza; las dos «␣Zuzanna», en 4 cada una.")],
                         "nada: se usan las fusiones aprendidas en el paso 1a."),
        "numeros": numeros([("«␣Zuzanna»:", f"{len(zz[0]['piezas'])} bytes → " + " → ".join(f"rango {nf(s['rango'])}" for s in zz[1:]) + f" → {len(zz[-1]['piezas'])} piezas."),
                            ("«␣girl»:", f"{len(gg[0]['piezas'])} bytes → " + " → ".join(f"rango {nf(s['rango'])}" for s in gg[1:]) + " → 1 pieza."),
                            ("Regla:", "en cada vuelta se miran las parejas vecinas que tienen fusión y se pega la de rango más bajo; se para cuando no queda ninguna.")]),
        "codigo": codigo(["src/llm/tokenizer/tokenizer.py", "src/llm/tokenizer/bpe.py"], ["Tokenizer.apply_merges", "adjacent_pairs", "merge_pair_in_word"],
                         [("codigo-apply-merges.html", "partir una palabra")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños."})

    # ── 1d ──
    out["numeros"] = capa("Poner número, por dentro", {
        "formas": formas([(f"{len(T)} piezas", "Trozos de texto."),
                          (f"{nf(tk['vocab'])} entradas", "El vocabulario: un diccionario pieza → número."),
                          (f"{len(ids)} números", f"Un {T_('m-vector', 'vector')} de {len(ids)} enteros entre 0 y 9.999.")],
                         "nada: el número de cada pieza es su puesto en el vocabulario."),
        "numeros": numeros([("Los 44:", '<code class="re">' + " ".join(map(str, ids)) + "</code>"),
                            ("«␣girl» →", f"<b>{ids[girl]}</b>; «␣Z» → <b>{ids[T.index(' Z')]}</b>; «anna» → <b>{ids[T.index('anna')]}</b>."),
                            ("Al revés:", f"juntando las piezas de estos {len(ids)} números sale el texto idéntico, letra a letra (comprobado).")]),
        "codigo": codigo(["src/llm/tokenizer/tokenizer.py"], ["Tokenizer.encode", "Tokenizer.encode_pretoken", "Tokenizer.decode"]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños."})

    # ── 2 ──
    Rd = R["datos"]
    out["lotes"] = capa("Los lotes, por dentro", {
        "formas": formas([(f"{nf(tk['cuentos'])} cuentos", "Pasados a números una sola vez."),
                          (f"{nf(Rd['total'])} piezas", f"Un {T_('m-vector', 'vector')} enorme: los cuentos uno detrás de otro."),
                          (f"{nf(d['datos']['train'])} + {nf(d['datos']['val'])}", f"Para aprender y para medir ({n(Rd['pct_val'] * 100, 1)} %)."),
                          ("32 × 128", f"Un lote de entrada: una {T_('m-matriz', 'matriz')} de 32 trozos (filas) de 128 piezas (columnas)."),
                          ("32 × 128", "Su objetivo: la misma matriz corrida una pieza.")],
                         "nada: los datos no cambian; el modelo aprende de ellos en la estación 7."),
        "numeros": numeros([("Por lote:", f"32 × 128 = <b>{nf(Rd['preguntas_lote'])}</b> preguntas con su respuesta."),
                            ("Inicios posibles:", f"{nf(Rd['inicios'])}: cualquier pieza del texto de entrenamiento puede empezar un trozo."),
                            ("En todo el entrenamiento:", f"{d['paso']} lotes × {nf(Rd['preguntas_lote'])} = {nf(Rd['vistas'])} predicciones, "
                             f"algo más de la mitad de las {nf(d['datos']['train'])} piezas (los trozos se eligen al azar y pueden repetirse)."),
                            ("Media:", f"{n(d['datos']['bytes_por_token'], 2)} letras por pieza.")]),
        "codigo": codigo(["src/llm/training/data.py"], ["prepare_token_files", "encode_file_in_parallel", "load_tokens", "get_batch"],
                         [("codigo-get-batch.html", "sacar un lote")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños. Filas × columnas."})

    # ── 3 ──
    Re = R["embedding"]
    out["significado"] = capa("La tabla de significados, por dentro", {
        "formas": formas([(f"{len(ids)}", f"Los {len(ids)} números del paso 1d."),
                          ("10.000 × 128", f"La tabla E: una {T_('m-matriz', 'matriz')} con una fila por pieza y 128 columnas."),
                          ("leer una fila", "El número 473 elige la fila 473. No hay ninguna cuenta."),
                          ("44 × 128", "Las 44 filas, una debajo de otra: 44 listas de 128 números.")],
                         f"la tabla E entera: 10.000 × 128 = {nf(M['parametros']['Embedding'])} números, el {n(M['parametros']['Embedding'] / M['total'] * 100, 1)} % del modelo."),
        "numeros": numeros([("«␣girl» = 473:", f"fila 473 → {vec(Re['x'])} (128 números, tamaño {n(Re['norma'], 1)})."),
                            ("Comprobado:", "la lista de «␣girl» en el modelo es exactamente esa fila."),
                            ("Ojo:", f"la capa de salida (estación 5) es <b>otra</b> tabla de 10.000 × 128, con sus propios {nf(M['parametros']['Capa de salida'])} números.")]),
        "codigo": codigo(["src/llm/model/layers.py"], ["Embedding"], [("codigo-embedding.html", "Embedding")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños. Filas × columnas."})

    # ── 4a · atención ──
    A = R["atencion"]
    ja = J["atencion"]
    pal = A["palabras"]
    gi = pal.index(" girl")
    out["mirar"] = capa("La atención por dentro", {
        "formas": formas([("44 × 128", f"Entran 44 listas ({T_('m-vector', 'vectores')}) de 128 números: una {T_('m-matriz', 'matriz')}. Antes se normalizan (RMSNorm)."),
                          ("3 de 44 × 32", "Por cabeza: consultas, claves y valores. 128 = 4 cabezas × 32."),
                          ("44 × 44", "Puntuación de cada palabra con cada palabra."),
                          ("44 × 44", "Porcentajes: cada fila suma 100 %. Es el mapa del dibujo."),
                          ("44 × 32", "Por cabeza: la mezcla de valores de cada palabra."),
                          ("44 × 128", "Las 4 cabezas juntas pasan por W<sub>O</sub>: 44 listas con contexto.")],
                         f"cuatro matrices de 128 × 128: W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub> y W<sub>O</sub> ({nf(A['w_por_bloque'])} números por bloque). Todo lo demás son cuentas con ellas."),
        "formula": formula([
            (m("q = n·W<sub>Q</sub> &nbsp; k = n·W<sub>K</sub> &nbsp; v = n·W<sub>V</sub>"), "De cada lista salen tres: la <b>consulta</b> (qué busco), la <b>clave</b> (cómo me encuentran) y el <b>valor</b> (qué entrego). Cada cabeza se queda con su trozo de 32."),
            (m("s<sub>ij</sub> = RoPE(q<sub>i</sub>) · RoPE(k<sub>j</sub>) ⁄ √32"), "<b>Puntuación:</b> cuánto encaja lo que busca i con lo que ofrece j. Antes, q y k se giran según su posición (RoPE)."),
            (m("s<sub>ij</sub> = −∞ &nbsp; si j viene después de i"), "<b>Máscara:</b> las palabras posteriores quedan fuera. Es el triángulo vacío del dibujo."),
            (m("a<sub>ij</sub> = e<sup>s<sub>ij</sub></sup> ⁄ Σ<sub>j</sub> e<sup>s<sub>ij</sub></sup>"), "<b>Porcentajes</b> (softmax): las puntuaciones de la fila se convierten en partes que suman 100 %."),
            (m("salida<sub>i</sub> = Σ<sub>j</sub> a<sub>ij</sub> · v<sub>j</sub>"), "<b>Mezcla:</b> la palabra i se lleva los valores de las demás, cada uno en la proporción de su porcentaje."),
            (m("atención<sub>i</sub> = [salida<sub>i</sub> de las 4 cabezas] · W<sub>O</sub>"), "<b>Juntar:</b> las 4 mezclas de 32 se ponen una al lado de otra (128) y pasan por una última matriz. Esto es lo que se suma a la lista."),
        ]),
        "juguete": juguete([pz("␣a"), pz("␣girl"), pz("␣named"), pz("␣Z") + ' <span class="desp">después</span>'], [
            (1, "Su clave k", ["[1, 0]", "[1, 1,5]", "[2, 0,5]", "[3, 1]"], ""),
            (2, "Puntuación q · k", ["1·1 + 2·0 = 1", "1·1 + 2·1,5 = 4", "1·2 + 2·0,5 = 3", "1·3 + 2·1 = 5"], ""),
            (None, "…dividida entre √2", [n(ja["escaladas"][w]) for w in ("␣a", "␣girl", "␣named", "␣Z")], ""),
            (3, "Máscara", [n(ja["escaladas"][w]) for w in ("␣a", "␣girl", "␣named")] + ["−∞"], ""),
            (4, f"e elevado a eso <small>(suma: {n(ja['suma'])})</small>", [n(ja["exps"][w]) for w in ("␣a", "␣girl", "␣named")] + ["0"], ""),
            (None, "<b>Porcentaje:</b> cada uno entre la suma", [f'<span class="mb" style="--w:{ja["pct"][w] * 100:.0f}"></span>{ja["pct"][w] * 100:.0f} %' for w in ("␣a", "␣girl", "␣named")] + ["0 %"], "pct"),
            (5, "Su valor v", ["[0, 1]", "[1, 0]", "[0, 0]", "no cuenta"], ""),
        ], ("<b>Mezcla:</b> la salida de «␣named»", m("0,07 · [0, 1] + 0,62 · [1, 0] + 0,31 · [0, 0] = <b>[0,62, 0,07]</b>")),
            "Casi todo lo que se lleva «␣named» viene de «␣girl». <b>En el modelo es igual</b>, con listas de 32 números por cabeza, RoPE y 8 palabras a la vista: a «␣girl» le toca el 68 %.", "«␣named» mira a…"),
        "numeros": numeros([
            ("Paso 1 ·", f"la consulta de «␣named» es q = {vec(A['q'])} (32 números, tamaño {n(A['q_norma'], 1)}); la clave de «␣girl», k = {vec(A['k_girl'])}."),
            ("Paso 2 ·", f"la tabla de abajo: q · k de «␣named» con cada palabra, y dividido entre √32 = {n(math.sqrt(32), 2)}. RoPE gira la primera pareja de números 1 radián por posición ({n(A['angulo_1'], 0)} en la posición 7) y la última, solo {n(A['angulo_ult'], 5)}."),
            ("Paso 3 ·", f"puede mirar 8 palabras (de «Once» a ella misma). Las otras {A['enmascaradas']} reciben −∞ y se quedan en 0 %."),
            ("Paso 4 ·", f"a(␣named, ␣girl) = <b>{n(A['pct'][gi], 3)}</b>; a «␣time» le toca {n(A['pct'][3], 3)}, y el resto se reparte entre las otras 6."),
            ("Paso 5 ·", f"salida = {n(A['pct'][gi], 3)} · v(␣girl) + … = {vec(A['salida'])} (tamaño {n(A['salida_norma'], 1)}). Así «␣named» se entera de que antes venía «␣girl»."),
            ("Paso 6 ·", f"juntas las 4 cabezas y pasadas por W<sub>O</sub>, la corrección mide {n(A['correccion_norma'], 2)} y se suma a la lista de «␣named», que medía {n(A['entra_norma'], 2)}."),
            ("Sin RoPE ·", f"con las mismas q y k sin girar, «␣time» se llevaría el {n(A['pct_sin_rope'][3] * 100, 1)} % y «␣girl» solo el {n(A['pct_sin_rope'][gi] * 100, 1)} %: el giro según la posición es lo que da ventaja a la palabra de al lado."),
        ], tabla([pz(w) for w in pal], [("q · k", [n(x) for x in A["puntos"]]), ("÷ √32", [n(x) for x in A["escaladas"]]),
                                         ("porcentaje", [f"{x * 100:.1f} %".replace(".", ",") for x in A["pct"]]),
                                         ("sin RoPE", [f"{x * 100:.1f} %".replace(".", ",") for x in A["pct_sin_rope"]])], marca=gi)),
        "simbolos": simbolos([
            ("n", f"la lista de la palabra, ya normalizada ({T_('rmsnorm', 'RMSNorm')})"),
            ("W", f"una {T_('m-matriz', 'matriz')} de números aprendidos (128 × 128)"),
            ("q, k, v", f"{T_('qkv', 'consulta, clave y valor')}: 32 números por cabeza"),
            ("i, j", "la palabra que mira (i) y la mirada (j), por su posición"),
            ("q · k", f"{T_('m-punto', 'producto punto')}: multiplicar número a número y sumar"),
            ("RoPE", f"{T_('rope', 'el giro según la posición')}"),
            ("√32", "32 es el tamaño de cada cabeza; evita puntuaciones enormes"),
            ("−∞", "tan bajo que su porcentaje sale 0"),
            ("e", f"{T_('m-exp-ln', 'el número e')} = 2,718…; e<sup>s</sup> convierte cualquier puntuación en un positivo"),
            ("Σ", f"{T_('m-sigma', '«suma de todas»')}: aquí, de todas las j"),
            ("a", "el porcentaje de atención; cada fila suma 1"),
            ("[ … ]", "poner las 4 cabezas una al lado de otra"),
        ]),
        "codigo": codigo(["src/llm/model/attention.py"], ["MultiHeadSelfAttention", "scaled_dot_product_attention", "causal_mask", "RotaryPositionalEmbedding"],
                         [("codigo-atencion.html", "la cuenta"), ("codigo-atencion-cabezas.html", "con cabezas")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños. Filas × columnas.",
        "formula": "para una palabra i que mira a una palabra j. Se hace igual en cada una de las 4 cabezas.",
        "juguete": "listas de 2 números en vez de 32, sin RoPE ni W<sub>O</sub>, para seguirlo con calculadora. «␣named» busca con q = [1, 2].",
        "numeros": "la fila de «␣named» (i = 7), bloque 2, cabeza 2: la misma del dibujo."})

    # ── 4b · el bloque: RMSNorm, suma residual, SwiGLU ──
    Bk, jb = R["bloque"], J["bloque"]
    out["sumar"] = capa("El bloque por dentro", {
        "formas": formas([("44 × 128", "Entra x: 44 listas con contexto."),
                          ("44 × 128", "RMSNorm: misma forma, cada lista con tamaño típico 1."),
                          ("44 × 128", "Atención (paso 4a): se <b>suma</b> a x."),
                          ("44 × 384", "SwiGLU agranda cada lista de 128 a 384 números…"),
                          ("44 × 128", "…y la devuelve a 128: se <b>suma</b> otra vez."),
                          ("× 4 bloques", "Lo mismo, 4 veces seguidas, cada bloque con sus números.")],
                         f"por bloque, las 4 matrices de la atención ({nf(A['w_por_bloque'])} números), las 3 de SwiGLU (3 × 128 × 384 = {nf(Bk['params_swiglu'])}) y los dos pesos g de RMSNorm (2 × 128)."),
        "formula": formula([
            (m("n = x ⁄ √(media(x²) + ε) ⊙ g"), "<b>RMSNorm:</b> dividir la lista por su tamaño típico, para que ningún número se dispare; g reescala cada número."),
            (m("h = x + Atención(n)"), "<b>Suma residual:</b> lo que trae la atención se suma; nada de lo anterior se pierde."),
            (m("n₂ = RMSNorm(h)"), "Otra vez normalizar, ahora antes del taller."),
            (m("f = W₂ · ( SiLU(W₁·n₂) ⊙ W₃·n₂ )"), "<b>SwiGLU:</b> agrandar a 384, dejar pasar unos números y frenar otros (la puerta W₃), y volver a 128."),
            (m("y = h + f"), "<b>Suma residual</b> otra vez: esto es lo que sale del bloque."),
        ]),
        "juguete": juguete([], [
            (1, "RMSNorm de x = [3, 4]", ["media(x²) = (9 + 16) ⁄ 2 = 12,5 &nbsp;→&nbsp; √12,5 = 3,54 &nbsp;→&nbsp; n = [3 ⁄ 3,54, 4 ⁄ 3,54] = <b>[0,85, 1,13]</b>"], ""),
            (2, "Sumar la atención", ["h = x + [0,5, −0,5] = [3 + 0,5, 4 − 0,5] = <b>[3,5, 3,5]</b>"], ""),
            (3, "RMSNorm de h", ["media(h²) = 12,25 &nbsp;→&nbsp; √12,25 = 3,5 &nbsp;→&nbsp; n₂ = <b>[1, 1]</b>"], ""),
            (4, "W₁ · n₂", ["W₁ = [[1, 1], [−1, 0]] &nbsp;→&nbsp; [1·1 + 1·1, −1·1 + 0·1] = <b>[2, −1]</b>"], ""),
            (4, "SiLU", ["[2 ⁄ (1 + e<sup>−2</sup>), −1 ⁄ (1 + e<sup>1</sup>)] = <b>[1,76, −0,27]</b> &nbsp; (el positivo pasa; el negativo casi se apaga)"], ""),
            (4, "La puerta W₃ · n₂", ["W₃ = [[0,5, 0], [1, 1]] &nbsp;→&nbsp; [0,5·1 + 0·1, 1·1 + 1·1] = <b>[0,5, 2]</b>"], ""),
            (4, "⊙ número a número", ["[1,76 · 0,5, −0,27 · 2] = <b>[0,88, −0,54]</b>"], ""),
            (4, "W₂ · (…)", ["W₂ = [[1, 0], [1, 1]] &nbsp;→&nbsp; [1·0,88 + 0·(−0,54), 1·0,88 + 1·(−0,54)] = <b>[0,88, 0,34]</b>"], ""),
            (5, "Sumar", ["y = h + f = [3,5 + 0,88, 3,5 + 0,34] = <b>[4,38, 3,84]</b>"], ""),
        ], None, f"La lista pasa de tamaño 5 a {n(math.hypot(*jb['y']), 2)}: el bloque suma, no reemplaza. <b>En el modelo es igual</b>: en el bloque 1, la lista de «␣girl» pasa de {n(Bk['norma_x'], 2)} a {n(Bk['norma_y'], 2)}."),
        "numeros": numeros([
            ("Paso 1 ·", f"x de «␣girl» = {vec(Bk['x'])} (tamaño {n(Bk['norma_x'], 2)}); media(x²) = {n(Bk['media2'], 4)} → √ = {n(Bk['rms'], 4)}; g = {vec(Bk['g'])} → n = {vec(Bk['n'])}."),
            ("Paso 2 ·", f"la atención trae {vec(Bk['att'])} (tamaño {n(Bk['norma_att'], 2)}) → h = {vec(Bk['h'])} (tamaño {n(Bk['norma_h'], 2)})."),
            ("Paso 4 ·", f"W₁·n₂ da {Bk['d_ff']} números ({Bk['positivos']} positivos): {vec(Bk['a1'])} → SiLU {vec(Bk['act'])}; la puerta W₃·n₂ = {vec(Bk['gate'])}; tras W₂, f = {vec(Bk['f'])} (tamaño {n(Bk['norma_f'], 2)})."),
            ("Paso 5 ·", f"y = h + f = {vec(Bk['y'])}: tamaño {n(Bk['norma_y'], 2)}. Es la lista de «␣girl» tras el bloque 1."),
        ]),
        "simbolos": simbolos([
            ("x", "la lista que entra al bloque"),
            ("media(x²)", "elevar cada número al cuadrado y hacer la media"),
            ("ε", "0,00001: evita dividir entre 0"),
            ("g", "128 pesos aprendidos de RMSNorm (empiezan en 1)"),
            ("⊙", "multiplicar número a número, sin sumar"),
            ("W₁, W₃", f"{T_('m-matriz', 'matrices')} de 128 → 384"),
            ("W₂", "matriz de 384 → 128"),
            ("SiLU(z)", "z ⁄ (1 + e<sup>−z</sup>): deja pasar los positivos y apaga suave los negativos"),
            ("W·n", f"{T_('m-matvec', 'matriz por vector')}: un producto punto por fila"),
            ("h, f, y", f"lista tras la atención, corrección de SwiGLU y lista final ({T_('residual', 'suma residual')})"),
        ]),
        "codigo": codigo(["src/llm/model/layers.py", "src/llm/model/transformer.py"], ["RMSNorm", "silu", "SwiGLU", "TransformerBlock"],
                         [("codigo-rmsnorm.html", "RMSNorm"), ("codigo-swiglu.html", "SwiGLU"), ("codigo-bloque.html", "el bloque")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños. Filas × columnas.",
        "formula": "lo que hace cada bloque con la lista de una palabra.",
        "juguete": "listas de 2 números en vez de 128 (y 2 en vez de 384), g = [1, 1] y la atención ya calculada: [0,5, −0,5].",
        "numeros": "la lista de «␣girl» en el bloque 1."})

    # ── 4c · la lente ──
    Rs = R["salida"]
    ln = M["lente_named"]
    out["formar"] = capa("La lente, por dentro", {
        "formas": formas([("44 × 128", "Las listas tras un bloque cualquiera (o sin bloques)."),
                          ("44 × 128", "RMSNorm final."),
                          ("44 × 10.000", "Por la capa de salida U (10.000 × 128): una puntuación por pieza."),
                          ("44 × 10.000", "Porcentajes; nos quedamos con las 3 favoritas.")],
                         "nada nuevo: usa la RMSNorm final y la capa de salida de la estación 5, antes de tiempo."),
        "formula": formula([
            (m("z = RMSNorm<sub>final</sub>(h<sub>ℓ</sub>)"), "Normalizar la lista que hay tras el bloque ℓ."),
            (m("s<sub>w</sub> = z · U<sub>w</sub>"), "Una puntuación para cada pieza w, como en la estación 5."),
            (m("p<sub>w</sub> = e<sup>s<sub>w</sub></sup> ⁄ Σ<sub>u</sub> e<sup>s<sub>u</sub></sup>"), "Porcentajes: las 3 más altas son las favoritas de cada ronda."),
        ]),
        "numeros": numeros([("Favorita tras «␣named», ronda a ronda:", " → ".join(f"{E(r_['tras'].replace('Embedding', 'sin bloques'))}: «{E(vis(r_['top'][0][0]))}» {n(r_['top'][0][1] * 100, 1)} %" for r_ in ln)),
                            ("Puntuación de esa favorita:", " → ".join(n(x, 2) for x in R["lente"]) + ": cada ronda la sube, y la apuesta se vuelve más segura.")]),
        "simbolos": simbolos([("h<sub>ℓ</sub>", "la lista tras el bloque ℓ (ℓ = 0 es sin bloques)"), ("z", "esa lista normalizada"),
                              ("U<sub>w</sub>", "la fila de la pieza w en la capa de salida"), ("s, p", "puntuación y porcentaje"),
                              ("Σ<sub>u</sub>", f"{T_('m-sigma', 'suma')} sobre las 10.000 piezas u")]),
        "codigo": codigo(["src/llm/model/transformer.py", "scripts/fabrica_global.py"], ["TransformerLM.final_norm", "TransformerLM.output_layer", "lens"]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños.", "formula": "la apuesta que haría el modelo si terminara tras el bloque ℓ.",
        "numeros": "la lista de «␣named» tras cada ronda."})

    # ── 5 · apostar ──
    js = J["salida"]
    top = Rs["top"]
    out["apostar"] = capa("La apuesta por dentro", {
        "formas": formas([("44 × 128", "Las listas tras 4 bloques."),
                          ("44 × 128", "RMSNorm final: z."),
                          ("10.000 × 128", f"La capa de salida U: una {T_('m-matriz', 'matriz')} con una fila por pieza."),
                          ("44 × 10.000", "Puntuaciones: cada lista z por cada fila de U."),
                          ("44 × 10.000", "Porcentajes: cada fila suma 100 %.")],
                         f"la capa de salida U: {nf(M['parametros']['Capa de salida'])} números, y los 128 pesos de la RMSNorm final."),
        "formula": formula([
            (m("z = RMSNorm<sub>final</sub>(y)"), "La lista tras los 4 bloques, normalizada."),
            (m("s<sub>w</sub> = z · U<sub>w</sub>"), f"<b>Puntuación</b> de la pieza w: {T_('m-punto', 'producto punto')} de z con su fila de U."),
            (m("p<sub>w</sub> = e<sup>s<sub>w</sub></sup> ⁄ Σ<sub>u</sub> e<sup>s<sub>u</sub></sup>"), "<b>Porcentajes</b> (softmax): todas las puntuaciones pasan a partes que suman 100 %. El código resta antes la más alta; el resultado no cambia."),
        ]),
        "juguete": juguete([pz("␣named"), pz("␣called"), pz("␣was")], [
            (2, "Su fila de U", ["[1, 0,5]", "[1, 0]", "[0, 0]"], ""),
            (2, "Puntuación z · U", ["1·1 + 2·0,5 = 2", "1·1 + 2·0 = 1", "1·0 + 2·0 = 0"], ""),
            (3, f"e elevado a eso <small>(suma: {n(js['suma'])})</small>", [n(js["e"][w]) for w in ("␣named", "␣called", "␣was")], ""),
            (3, "<b>Porcentaje:</b> cada uno entre la suma", [f'<span class="mb" style="--w:{js["p"][w] * 100:.0f}"></span>{n(js["p"][w] * 100, 1)} %' for w in ("␣named", "␣called", "␣was")], "pct"),
        ], None, f"La puntuación más alta se lleva mucho más que su parte, porque e<sup>s</sup> crece muy deprisa. <b>En el modelo es igual</b>, con 10.000 piezas: tras «␣girl», «␣named» tiene la puntuación más alta ({n(top[0][1], 2)}) y se lleva el {n(top[0][2] * 100, 0)} %."),
        "numeros": numeros([
            ("Paso 1 ·", f"z de «␣girl» = {vec(Rs['z'])}."),
            ("Paso 2 ·", "las 3 más altas de 10.000: " + " · ".join(f"«{E(vis(w))}» {n(s_, 3)}" for w, s_, _ in top) + f"; la más baja, {n(Rs['min'], 2)}."),
            ("Paso 3 ·", f"ln Σ e<sup>s</sup> = {n(Rs['lse'], 4)}, así que p(␣named) = e<sup>{n(Rs['logit_named'], 4)} − {n(Rs['lse'], 4)}</sup> = <b>{n(top[0][2], 4)}</b>; «␣called» {n(top[1][2] * 100, 2)} %, «␣came» {n(top[2][2] * 100, 2)} %. Los 10.000 suman {n(Rs['suma_p'], 4)}."),
        ]),
        "simbolos": simbolos([("z", "la lista final de la posición, normalizada"), ("U", f"la capa de salida: {T_('m-matriz', 'matriz')} de 10.000 × 128"),
                              ("U<sub>w</sub>", "la fila de la pieza w"), ("s<sub>w</sub>", "la puntuación de w (en inglés, logit)"),
                              ("e", f"{T_('m-exp-ln', 'el número e')} = 2,718…"), ("Σ<sub>u</sub>", f"{T_('m-sigma', 'suma')} sobre las 10.000 piezas u"),
                              ("p<sub>w</sub>", "el porcentaje de w; todos suman 1")]),
        "codigo": codigo(["src/llm/model/transformer.py", "src/llm/model/layers.py"], ["TransformerLM.forward", "RMSNorm", "Linear", "softmax"],
                         [("codigo-modelo.html", "el modelo"), ("codigo-softmax.html", "softmax")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños. Filas × columnas.", "formula": "para una posición y cada pieza w del vocabulario.",
        "juguete": "z = [1, 2] y 3 piezas en vez de 10.000.", "numeros": "la posición de «␣girl»: ¿qué viene después?"})

    # ── 6 · la nota ──
    jn = J["nota"]
    P = M["posiciones"]
    pz_named = P[named]
    perdidas = [p_["perdida"] for p_ in P[:-1]]
    out["nota"] = capa("La nota por dentro", {
        "formas": formas([("44 × 10.000", "Los porcentajes de la estación 5."),
                          ("43", "En cada posición con respuesta, el porcentaje de la pieza correcta."),
                          ("43", "Una nota por posición."),
                          ("1", "La media: un solo número.")],
                         "nada: la nota solo mide. Es lo que el entrenamiento intentará bajar."),
        "formula": formula([
            (m("ℓ<sub>t</sub> = −ln p<sub>t</sub>(correcta)"), f"<b>Nota de la posición t:</b> 0 si dio el 100 % a la correcta; crece cuanto menos le dio ({T_('m-exp-ln', 'ln')})."),
            (m("<span class='ol'>ℓ</span> = (1 ⁄ 43) · Σ<sub>t</sub> ℓ<sub>t</sub>"), "<b>Media</b> de las 43 posiciones: la nota del texto."),
            (m("ℓ<sub>t</sub> = ln Σ<sub>u</sub> e<sup>s<sub>u</sub></sup> − s<sub>correcta</sub>"), "La misma cuenta, como la hace el código: sin calcular porcentajes, para no desbordar."),
        ]),
        "juguete": juguete(["acertó", "falló"], [
            (None, "Porcentaje de la correcta", ["66,5 %", "9,0 %"], ""),
            (1, "Nota −ln p", ["−ln 0,665 = <b>0,41</b>", "−ln 0,090 = <b>2,41</b>"], ""),
        ], ("<b>Media</b> de las dos", m("(0,41 + 2,41) ⁄ 2 = <b>1,41</b>")),
            f"La posición que falla pesa mucho más en la media. <b>En el modelo</b>: tras «␣girl», 87 % → nota {n(P[girl]['perdida'], 2)}; tras «␣named», la correcta («␣Z») se lleva un {n(math.exp(-pz_named['perdida']) * 100, 5)} % → nota {n(pz_named['perdida'], 2)}. Media de 43: {n(M['perdida_media'], 2)}."),
        "numeros": numeros([
            ("«␣girl» → «␣named»:", f"−ln {n(M['seguir']['p'], 5)} = <b>{n(M['seguir']['perdida'], 4)}</b>; con la cuenta del código, {n(M['seguir']['logsumexp'], 4)} − {n(M['seguir']['logit'], 4)} = {n(M['seguir']['logsumexp'] - M['seguir']['logit'], 4)}."),
            ("Las 5 peores:", " · ".join(f"tras «{E(vis(P[i]['token']))}» → {n(P[i]['perdida'], 2)}" for i in sorted(range(len(P) - 1), key=lambda i: -P[i]["perdida"])[:5])),
            ("La media:", f"suma {n(sum(perdidas), 2)} ⁄ 43 = <b>{n(M['perdida_media'], 4)}</b>."),
        ]),
        "simbolos": simbolos([("t", "una posición del texto"), ("p<sub>t</sub>(correcta)", "el porcentaje que el modelo dio a la pieza que de verdad venía"),
                              ("ln", f"{T_('m-exp-ln', 'logaritmo natural')}: ln 1 = 0; ln de algo pequeño es muy negativo"),
                              ("ℓ, <span class='ol'>ℓ</span>", "la nota de una posición y la media"), ("Σ<sub>t</sub>", f"{T_('m-sigma', 'suma')} de todas las posiciones"),
                              ("s", "las puntuaciones de la estación 5")]),
        "codigo": codigo(["src/llm/training/loss.py"], ["cross_entropy"], [("codigo-perdida.html", "la pérdida")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños.", "formula": "para las 43 posiciones que tienen una pieza siguiente.",
        "juguete": "dos posiciones, con los porcentajes del ejemplo de la estación 5.", "numeros": "el texto de Zuzanna."})

    # ── 7a · un paso ──
    Ep, ja7 = EN["paso"], J["adamw"]
    mueve = Ep["despues"]["w"] - Ep["antes"]["w"]
    out["paso"] = capa("Un paso de aprendizaje, por dentro", {
        "formas": formas([("1 nota", "La media de la estación 6."),
                          (f"{nf(M['total'])}", "Gradiente: un número por cada peso, con la misma forma que cada matriz (10.000 × 128, 128 × 128…)."),
                          ("1", "El tamaño de todos los gradientes juntos: si pasa de 1, se encogen."),
                          (f"2 × {nf(M['total'])}", "AdamW guarda dos medias por peso: m (hacia dónde) y v (cuánto se mueve)."),
                          (f"{nf(M['total'])}", "Pesos nuevos, cada uno movido un poquito.")],
                         "aquí es donde se aprende todo: los 3,4 millones de números cambian un poco."),
        "formula": formula([
            (m("g = ∂<span class='ol'>ℓ</span> ⁄ ∂w"), f"<b>Gradiente</b> de cada peso w: cuánto subiría la nota si w subiera un poco ({T_('m-derivada', 'la pendiente')})."),
            (m("‖g‖ = √(Σ g²) ; &nbsp; g ← g · mín(1, 1 ⁄ (‖g‖ + 10⁻⁶))"), "<b>Recorte:</b> si todas las flechas juntas miden más de 1, se encogen todas en la misma proporción."),
            (m("w ← w · (1 − lr · λ)"), "<b>Decaimiento:</b> encoger un poco cada peso, aparte de lo que diga el gradiente."),
            (m("m ← β₁ · m + (1 − β₁) · g"), "<b>Hacia dónde:</b> media de los gradientes recientes."),
            (m("v ← β₂ · v + (1 − β₂) · g²"), "<b>Cuánto se mueve:</b> media de los gradientes al cuadrado."),
            (m("w ← w − lr ⁄ (1 − β₁<sup>t</sup>) · m ⁄ (√v ⁄ √(1 − β₂<sup>t</sup>) + ε)"), "<b>El paso:</b> moverse en la dirección de m, más prudente cuanto más grande es v. Los (1 − β<sup>t</sup>) corrigen que m y v empiezan en 0."),
        ]),
        "juguete": juguete([], [
            (2, "Tamaño de g = [3, 4]", ["√(3² + 4²) = √25 = <b>5</b> &nbsp;→&nbsp; pasa de 1"], ""),
            (2, "Recorte", ["g · 1 ⁄ 5 = <b>[0,6, 0,8]</b>"], ""),
            (3, "Decaimiento de w = 0,5", ["0,5 · (1 − 0,1 · 0,1) = <b>0,495</b>"], ""),
            (4, "m (empieza en 0)", ["0,9 · 0 + 0,1 · 0,6 = <b>0,060</b>"], ""),
            (5, "v (empieza en 0)", ["0,95 · 0 + 0,05 · 0,6² = <b>0,018</b>"], ""),
            (6, "Corregir m y v (t = 1)", ["0,060 ⁄ (1 − 0,9) = 0,60 &nbsp;·&nbsp; 0,018 ⁄ (1 − 0,95) = 0,36 &nbsp;→&nbsp; √0,36 = 0,6"], ""),
            (6, "El paso", ["0,1 · 0,60 ⁄ 0,6 = <b>0,100</b>"], ""),
            (6, "Peso nuevo", ["0,495 − 0,100 = <b>0,395</b>"], ""),
        ], None, f"En el primer paso, AdamW mueve cada peso casi exactamente lr. <b>En el modelo</b> el learning rate es mucho más pequeño ({ci(Ep['lr'])}) y el peso que seguimos se mueve solo {ci(mueve, 2)}."),
        "numeros": numeros([
            ("Peso seguido:", f"el primer número de la fila de «␣girl» en la tabla E, w = {n(Ep['antes']['w'], 7)}."),
            ("Paso 1 ·", f"su gradiente, con el texto de Zuzanna: g = {ci(Ep['g_bruto'])}."),
            ("Paso 2 ·", f"‖g‖ de todo el modelo = {n(Ep['norma'], 4)} → se multiplica todo por {n(Ep['escala'], 3)} → g = {ci(Ep['antes']['g'])}."),
            ("Pasos 4–5 ·", f"m: {ci(Ep['antes']['m'])} → {ci(Ep['despues']['m'])} · v: {ci(Ep['antes']['v'])} → {ci(Ep['despues']['v'])}."),
            ("Paso 6 ·", f"t = {Ep['t']}, lr = {ci(Ep['lr'])}, λ = {n(Ep['wd'], 1)}, β₁ = {n(Ep['beta1'], 2)}, β₂ = {n(Ep['beta2'], 2)} → w = <b>{n(Ep['despues']['w'], 7)}</b>."),
            ("Resultado ·", f"con los 3,4 millones movidos así, la nota del texto baja de {n(Ep['perdida_antes'], 4)} a {n(Ep['perdida_despues'], 4)}."),
        ]),
        "simbolos": simbolos([("w", "un peso cualquiera del modelo"), ("<span class='ol'>ℓ</span>", "la nota media (estación 6)"),
                              ("∂<span class='ol'>ℓ</span> ⁄ ∂w", f"{T_('m-derivada', 'derivada')}: cuánto cambia la nota si w cambia un poco"),
                              ("‖g‖", "el tamaño de todos los gradientes juntos, como si fueran una sola lista"),
                              ("lr", f"{T_('learning-rate', 'learning rate')}: el tamaño del paso"), ("λ", "0,1: cuánto se encoge cada peso"),
                              ("β₁, β₂", "0,9 y 0,95: cuánta memoria tienen m y v"), ("t", "el número de paso (cuántas veces se ha corregido)"),
                              ("m, v", "las dos medias que AdamW guarda por cada peso"), ("ε", "10⁻⁸: evita dividir entre 0"),
                              ("Σ", f"{T_('m-sigma', 'suma')} de todos los gradientes al cuadrado")]),
        "codigo": codigo(["src/llm/training/optimizer.py", "src/llm/training/loop.py"], ["AdamW.step", "clip_gradient_norm", "train_one_step"],
                         [("codigo-recorte.html", "el recorte"), ("codigo-adamw.html", "AdamW"), ("codigo-paso-entrenamiento.html", "un paso")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños.", "formula": "para cada peso w del modelo, en cada paso t.",
        "juguete": "dos gradientes en vez de 3,4 millones; lr = 0,1, λ = 0,1 y t = 1 (el primer paso), para que salga redondo.",
        "numeros": "el paso extra con el texto de Zuzanna, desde el modelo entrenado."})

    # ── 7b · repetir ──
    lr = R["lr"]
    out["curva"] = capa("El entrenamiento entero, por dentro", {
        "formas": formas([("32 × 128", "Un lote nuevo en cada paso (estación 2)."),
                          ("1 nota", "Su media, como en la estación 6."),
                          (nf(M["total"]), "Una corrección por peso (paso 7a)."),
                          (f"× {d['paso']}", "Repetido 702 veces, cada una con su learning rate."),
                          ("cada 100", "8 lotes de cuentos no vistos → la nota de validación.")],
                         "los mismos 3.413.120 números del paso 7a, 702 veces."),
        "formula": formula([
            (m("lr<sub>t</sub> = máx · t ⁄ 100 &nbsp; si t &lt; 100"), "<b>Calentamiento:</b> los primeros 100 pasos, el paso crece en línea recta."),
            (m("avance = (t − 100) ⁄ (800 − 100)"), "Qué parte del camino lleva, de 0 a 1."),
            (m("lr<sub>t</sub> = mín + ½ · (1 + cos(π · avance)) · (máx − mín)"), "<b>Bajada en coseno:</b> el paso se encoge despacio, deprisa y otra vez despacio."),
            (m("validación = media de 8 notas de lotes no vistos"), "La nota con cuentos que el modelo nunca usa para aprender."),
        ]),
        "juguete": juguete(["paso 50", "paso 450"], [
            (1, "¿Calentando?", ["sí: 0,001 · 50 ⁄ 100 = <b>0,0005</b>", "no (450 ≥ 100)"], ""),
            (2, "Avance", ["—", "(450 − 100) ⁄ 700 = 0,5"], ""),
            (3, "Coseno", ["—", "cos(π · 0,5) = 0 &nbsp;→&nbsp; 0,0001 + ½ · (1 + 0) · 0,0009 = <b>0,00055</b>"], ""),
        ], None, "A mitad de la bajada, el learning rate está justo a medio camino entre el máximo y el mínimo. <b>En el modelo</b>, en el último paso (702) ya va por " + ci(lr["702"]) + "."),
        "numeros": numeros([
            ("Learning rate:", " · ".join(f"paso {k}: {ci(v)}" for k, v in lr.items()) + "."),
            ("Primera nota:", f"{n(EN['curva'][0][1], 4)}, casi exactamente ln 10.000 = {n(math.log(10000), 4)}: al principio el modelo reparte por igual entre las 10.000 piezas."),
            ("Validación:", " · ".join(f"{s}: {n(v, 2)}" for s, v in EN["validacion"]) + "."),
            ("Fin:", f"el programa estaba pensado para 800 pasos; el entrenamiento se paró en el {d['paso']}."),
        ]),
        "simbolos": simbolos([("t", "el número de paso"), ("máx, mín", "0,001 y 0,0001: el learning rate más alto y el más bajo"),
                              ("π", "3,14159…"), ("cos", "el coseno: va de 1 a −1; aquí da la forma de la bajada"),
                              ("lr<sub>t</sub>", f"{T_('learning-rate', 'learning rate')} del paso t")]),
        "codigo": codigo(["src/llm/training/optimizer.py", "src/llm/training/loop.py", "src/llm/train.py"], ["cosine_learning_rate", "train_one_step", "estimate_validation_loss"],
                         [("codigo-learning-rate.html", "el learning rate"), ("codigo-paso-entrenamiento.html", "un paso")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños.", "formula": "el learning rate de cada paso t, y la nota de validación.",
        "juguete": "dos pasos elegidos para que las cuentas salgan redondas, con los ajustes reales (máx 0,001, mín 0,0001).",
        "numeros": "el entrenamiento de runs/tiny."})

    # ── 8 · escribir ──
    Rg, G0 = R["generar"], G["pasos"][0]
    out["escribir"] = capa("Escribir, por dentro", {
        "formas": formas([("hasta 128", "Las piezas del texto (las últimas 128 si hay más)."),
                          ("10.000", "Solo las puntuaciones de la <b>última</b> posición."),
                          (f"{Rg['quedan_k']} → {Rg['quedan_p']}", f"Tras top-k quedan {Rg['quedan_k']}; tras top-p, {Rg['quedan_p']} (en la primera vuelta)."),
                          ("1 pieza", "Se elige con azar y se añade al texto."),
                          (f"{nf(Rg['por_palabra'])} por palabra", "La caché guarda, en cada uno de los 4 bloques, su clave y su valor (2 × 128).")],
                         "nada: la temperatura, k y p se eligen a mano."),
        "formula": formula([
            (m("s′ = s ⁄ T"), f"<b>{T_('temperatura', 'Temperatura')}:</b> T &lt; 1 separa más las puntuaciones (más seguro); T &gt; 1 las junta (más arriesgado)."),
            (m("top-k: s′<sub>w</sub> = −∞ si w no está entre las k mejores"), "Solo quedan las k puntuaciones más altas."),
            (m("top-p: s′<sub>w</sub> = −∞ si las anteriores ya suman ≥ p"), "Ordenadas de mayor a menor, sobra la que llega cuando las de antes ya cubren p."),
            (m("p<sub>w</sub> = e<sup>s′<sub>w</sub></sup> ⁄ Σ<sub>u</sub> e<sup>s′<sub>u</sub></sup>"), "Porcentajes de las que quedan."),
            (m("elegida = la primera w con Σ<sub>u ≤ w</sub> p<sub>u</sub> &gt; u"), "<b>El azar:</b> u es un número al azar entre 0 y 1; los porcentajes se ponen en fila (en el orden del vocabulario) y gana el tramo donde cae u."),
            (m("K, V de cada palabra: se calculan una vez y se guardan"), f"<b>{T_('cache', 'Caché')}:</b> cada vuelta solo calcula las de la palabra nueva."),
        ]),
        "juguete": juguete([pz("\n"), pz("␣She"), pz("␣Lily"), pz("␣The")], [
            (None, "Puntuación s", ["2", "1", "0", "−1"], ""),
            (1, "÷ T (0,5)", ["4", "2", "0", "−2"], ""),
            (2, "top-k (k = 3)", ["4", "2", "0", "−∞"], ""),
            (3, "Porcentaje de las 3 <small>(e⁴ = 54,60 · e² = 7,39 · e⁰ = 1; suma 62,99)</small>", ["86,7 %", "11,7 %", "1,6 %", "0 %"], ""),
            (3, "Suman las de antes", ["0", "86,7 %", "98,4 % ≥ 90 %: fuera", "—"], ""),
            (4, "<b>Porcentaje final</b>", ['<span class="mb" style="--w:88"></span>88,1 %', '<span class="mb" style="--w:12"></span>11,9 %', "0 %", "0 %"], "pct"),
            (5, "En fila (acumulado)", ["0 → 0,881", "0,881 → 1", "—", "—"], ""),
        ], ("<b>El azar:</b> u = 0,95", "0,95 cae en el tramo de 0,881 a 1 → gana <b>«␣She»</b>"),
            f"<b>En el modelo</b>, la primera vuelta: T = {n(G['temperatura'], 1)}, k = {G['top_k']}, p = {n(G['top_p'], 1)}; quedan {Rg['quedan_p']} piezas y u = {n(Rg['u'], 4)} cae en el tramo de «⏎»."),
        "numeros": numeros([
            ("Paso 1 ·", "las 5 puntuaciones más altas tras el punto final del texto, con y sin ÷ 0,8 (tabla)."),
            ("Pasos 2–3 ·", f"top-k deja {Rg['quedan_k']}; top-p (0,9) deja {Rg['quedan_p']}: " + ", ".join(f"«{E(vis(w))}»" for w, _, _ in Rg["acumulado"]) + "."),
            ("Paso 5 ·", f"en el orden del vocabulario, «⏎» (número {Rg['acumulado'][0][1]}) ocupa de 0 a {n(Rg['acumulado'][0][2], 3)}; u = {n(Rg['u'], 4)} cae ahí → <b>«⏎»</b>."),
            ("Caché ·", f"{nf(Rg['por_palabra'])} números por palabra; al terminar guarda {Rg['guardadas_fin']} palabras = {nf(Rg['guardadas_fin'] * Rg['por_palabra'])} números. Con caché y sin caché sale el mismo texto (comprobado)."),
        ], tabla(["s", "s ÷ 0,8", "% sin filtros", "% final"], [(pz(w), [n(a, 2), n(b, 2), f"{n(c * 100, 1)} %", f"{n(e_ * 100, 1)} %"]) for w, a, b, c, e_ in Rg["top"]])),
        "simbolos": simbolos([("s", "las puntuaciones de la estación 5, en la última posición"), ("T", "temperatura (0,8)"),
                              ("k", "cuántas mejores quedan en top-k (40)"), ("p (top-p)", "0,9: no confundir con los porcentajes p<sub>w</sub>"),
                              ("−∞", "fuera: su porcentaje sale 0"), ("u", "el número al azar, entre 0 y 1 (semilla 7)"),
                              ("Σ<sub>u ≤ w</sub>", f"{T_('m-sigma', 'suma')} de los porcentajes hasta w: el acumulado"),
                              ("K, V", "las claves y los valores de la atención (paso 4a)")]),
        "codigo": codigo(["src/llm/model/generation.py", "src/llm/model/attention.py"], ["choose_next_token", "filter_logits", "generate_with_cache", "KVCache"],
                         [("codigo-elegir-palabra.html", "elegir"), ("codigo-filtros.html", "filtros"), ("codigo-cache.html", "caché")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños.", "formula": "una vuelta: elegir la pieza siguiente.",
        "juguete": "4 piezas en vez de 10.000; T = 0,5, k = 3, p = 0,9 y u = 0,95.", "numeros": "la primera pieza que escribe tras el texto de Zuzanna."})

    # ── 9 · examen ──
    res = ev["results"]
    out["examen"] = capa("El examen, por dentro", {
        "formas": formas([("512 × 128", "512 trozos de validación, siempre los mismos."),
                          (nf(R["evaluar"]["predicciones"]), "Predicciones: una nota por posición."),
                          ("1", "La media."),
                          ("1", "e elevado a la media: la perplejidad.")],
                         "nada: solo mide."),
        "formula": formula([
            (m("<span class='ol'>ℓ</span> = (1 ⁄ 65.536) · Σ<sub>t</sub> ℓ<sub>t</sub>"), "La nota media, igual que en la estación 6, con 65.536 predicciones."),
            (m("perplejidad = e<sup><span class='ol'>ℓ</span></sup>"), f"Deshace el logaritmo de la nota ({T_('m-exp-ln', 'e y ln')}): se lee como «entre cuántas piezas duda»."),
            (m("top-1 = aciertos ⁄ preguntas"), "En el examen de 100 palabras tapadas: cuántas veces su favorita es la correcta."),
        ]),
        "juguete": juguete([], [
            (1, "Tres notas: 0,5, 1,0 y 1,5", ["media = (0,5 + 1,0 + 1,5) ⁄ 3 = <b>1,0</b>"], ""),
            (2, "Perplejidad", ["e<sup>1,0</sup> = <b>2,72</b>: duda entre unas 2,7 piezas"], ""),
            (2, "Si dudara a partes iguales entre 4", ["le da 25 % a la correcta → nota −ln 0,25 = 1,386 → e<sup>1,386</sup> = <b>4,00</b>"], ""),
        ], None, f"Por eso la perplejidad se lee como «entre cuántas duda». <b>En el modelo</b>: e<sup>{n(res[-1]['loss'], 4)}</sup> = {n(res[-1]['perplexity'], 2)}."),
        "numeros": numeros([("Al empezar (paso 0):", f"e<sup>{n(res[0]['loss'], 4)}</sup> = {n(res[0]['perplexity'], 1)}: tanto como el vocabulario entero."),
                            ("Con el texto de Zuzanna:", f"e<sup>{n(M['perdida_media'], 4)}</sup> = {n(M['perplejidad'], 2)}, por el nombre raro.")],
                           tabla(["nota media", "perplejidad", "top-1", "top-5"], [(f"paso {r_['step']}", [n(r_["loss"], 4), n(r_["perplexity"], 2), f"{r_['top1'] * 100:.0f} %", f"{r_['top5'] * 100:.0f} %"]) for r_ in res])),
        "simbolos": simbolos([("<span class='ol'>ℓ</span>", "la nota media (estación 6)"), ("e", f"{T_('m-exp-ln', 'el número e')} = 2,718…"),
                              ("Σ<sub>t</sub>", f"{T_('m-sigma', 'suma')} de las 65.536 posiciones"), ("top-1, top-5", "la correcta es su favorita / está entre sus 5 favoritas")]),
        "codigo": codigo(["src/llm/evaluation.py", "src/llm/evaluate.py"], ["perplexity", "build_cloze_exam", "score_cloze_exam"],
                         [("codigo-perplejidad.html", "perplejidad")]),
    }, {"formas": "lo mismo que «Entra → Sale», con sus tamaños.", "formula": "sobre los 512 trozos de validación.",
        "juguete": "tres notas inventadas.", "numeros": "los 5 checkpoints de runs/tiny."})
    return out


# ─────────────── «Matemáticas mínimas»: entradas del diccionario con dibujo ───────────────
def _cel(x, cls=""):
    return f'<span class="dc {cls}">{x}</span>'


MATES = [
    ("m-vector", "Matemáticas mínimas", "Vector", "Una lista de números en fila. Su tamaño es cuántos números tiene. Cada pieza del texto se convierte en un vector de 128.",
     "[0,3, −1,2, 0,8]  → 3 números",
     '<div class="dib">' + "".join(_cel(x) for x in ("0,3", "−1,2", "0,8")) + "</div>"),
    ("m-matriz", "Matemáticas mínimas", "Matriz", "Una tabla de números: filas × columnas. 44 listas de 128 números, una debajo de otra, son una matriz de 44 × 128. «Leer una fila» es quedarse con una de esas listas.",
     "3 filas × 2 columnas",
     '<div class="dib grid" style="grid-template-columns:repeat(2,34px)">' + "".join(_cel(x, "on" if k in (2, 3) else "") for k, x in enumerate(("1", "0", "2", "5", "0", "3"))) + '</div><small class="dl">fila 2 = [2, 5]</small>'),
    ("m-matvec", "Matemáticas mínimas", "Matriz por vector", "Cada fila de la matriz hace un producto punto con el vector; cada resultado es un número de la lista nueva. Así una lista de 128 números se convierte en otra (de 128, de 384…).",
     "[[1, 1], [−1, 0]] · [1, 2] = [3, −1]",
     '<div class="dib">' + '<span class="dib grid" style="grid-template-columns:repeat(2,30px)">' + "".join(_cel(x, "on" if k < 2 else "") for k, x in enumerate(("1", "1", "−1", "0"))) + "</span><span class=\"dop\">·</span>"
     + '<span class="dib col">' + _cel("1") + _cel("2") + '</span><span class="dop">=</span><span class="dib col">' + _cel("3", "on") + _cel("−1") + "</span></div>"),
    ("m-punto", "Matemáticas mínimas", "Producto punto", "Multiplicar dos listas número a número y sumar. Da un solo número: grande si las dos listas «apuntan» hacia el mismo lado.",
     "[1, 2] · [3, 1] = 1·3 + 2·1 = 5",
     '<div class="dib">' + _cel("1") + _cel("2") + '<span class="dop">·</span>' + _cel("3") + _cel("1") + '<span class="dop">=</span><span class="dtx">1·3 + 2·1 =</span>' + _cel("5", "on") + "</div>"),
    ("m-sigma", "Matemáticas mínimas", "Σ (suma)", "La letra griega sigma quiere decir «suma todos». Lo que lleva debajo dice sobre qué se suma: Σⱼ es «para todas las j».",
     "Σⱼ aⱼ = a₁ + a₂ + a₃",
     '<div class="dib"><span class="dsig">Σ</span><span class="dtx">a₁ + a₂ + a₃ + …</span></div>'),
    ("m-exp-ln", "Matemáticas mínimas", "e y ln", "e = 2,718… es un número especial. eˣ siempre es positivo y crece muy deprisa: sirve para convertir puntuaciones en porcentajes. ln es lo contrario: ln(eˣ) = x; ln 1 = 0, y ln de un número pequeño es muy negativo.",
     "e⁰ = 1   e¹ = 2,72   e² = 7,39\nln 1 = 0   ln 0,5 = −0,69",
     '<svg class="dsvg" viewBox="0 0 160 90"><line x1="10" y1="80" x2="155" y2="80" class="eje"/><line x1="70" y1="5" x2="70" y2="88" class="eje"/>'
     '<path d="M10,79 C40,78 60,74 70,70 C82,64 92,50 100,32 C104,22 107,12 109,4" class="c1"/><path d="M73,88 C76,70 85,58 100,52 C118,45 135,42 155,40" class="c2"/>'
     '<text x="112" y="14" class="t1">eˣ</text><text x="135" y="36" class="t2">ln x</text></svg>'),
    ("m-derivada", "Matemáticas mínimas", "Derivada (pendiente)", "Cuánto cambia un resultado si una de sus entradas cambia un poquito: la inclinación de la curva en ese punto. El gradiente es la derivada de la nota respecto a cada peso.",
     "pendiente + → bajar w baja la nota\npendiente − → subir w baja la nota",
     '<svg class="dsvg" viewBox="0 0 160 90"><path d="M10,15 C40,85 110,85 150,20" class="c1"/><line x1="70" y1="40" x2="130" y2="78" class="tg"/><circle cx="100" cy="64" r="4" class="pt"/>'
     '<text x="104" y="58" class="t2">pendiente</text></svg>'),
]

# Ideas de la versión original que faltaban en el diccionario.
NUEVAS = [
    ("corpus", "Datos", "Corpus y cuento", "Todos los textos de entrenamiento: 27.631 cuentos de TinyStories, separados por la marca <|endoftext|>.", "cuento 1 <|endoftext|> cuento 2 …"),
    ("rmsnorm", "Modelo", "RMSNorm", "Divide cada lista por su tamaño típico (raíz de la media de los cuadrados) para que ningún número se dispare, y la reescala con unos pesos aprendidos.", "x ⁄ √media(x²) · g"),
    ("qkv", "Modelo", "Consulta, clave y valor", "De cada lista salen tres: la consulta (qué busco), la clave (cómo me encuentran) y el valor (qué entrego si me eligen).", "q = n·W_Q   k = n·W_K   v = n·W_V"),
    ("rope", "Modelo", "RoPE", "Gira cada pareja de números de la consulta y la clave un ángulo que depende de la posición. Así, al compararlas, cuenta la distancia entre dos palabras.", "posición 7 → la primera pareja gira 7 radianes"),
    ("residual", "Modelo", "Suma residual", "Cada pieza del bloque suma una corrección a la lista en vez de reemplazarla. Así nada de lo anterior se pierde.", "h = x + atención(n)"),
    ("recorte", "Aprender", "Recorte", "Si el tamaño de todos los gradientes juntos pasa de 1, se encogen todos en la misma proporción. Evita pasos gigantes por un lote raro.", "‖g‖ = 7,52 → × 0,133"),
    ("checkpoint", "Aprender", "Checkpoint", "Una foto guardada del entrenamiento: los pesos, el estado de AdamW y el azar. Hay 5: pasos 0, 200, 400, 600 y 702.", "runs/tiny/step_000702.pt"),
]
