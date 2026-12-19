"""El contenido de docs/visual/global.html («La fábrica entera»), con los números reales de fabrica_global.compute().

Cada bloque es una escena con pasos ya dibujados (HTML). La plantilla solo los enseña uno a uno.
Formato de un bloque:
  id, estacion (1–9, o 10 = «Cómo se conecta todo»), titulo, que_es (con [[termino|texto]] para el diccionario),
  variantes {nombre: [{"html": …, "fijate": … o None}]}, variante (la inicial), por_que, detalle, resaltar (posiciones del texto).
"""

import html
import math

E = lambda s: html.escape(str(s), quote=False)


def nf(n, d=0):
    s = f"{n:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def vis(t):
    return t.replace(" ", "␣").replace("\n", "⏎")


def ch(t, cls=""):
    return f'<span class="pz {cls}">{E(vis(t))}</span>'


def chips(lista, cls=None, sep=""):
    cls = cls or [""] * len(lista)
    return '<span class="pzs">' + sep.join(ch(t, c) for t, c in zip(lista, cls)) + "</span>"


def fila(izq, der, cls=""):
    return f'<div class="fila {cls}"><div class="fi">{izq}</div><div class="fd">{der}</div></div>'


def barra(etiqueta, valor, maximo, texto, cls=""):
    ancho = max(0.5, min(100, valor / maximo * 100)) if maximo else 0
    return f'<div class="br {cls}"><div class="bl">{etiqueta}</div><div class="bt"><div class="bf" style="width:{ancho:.1f}%"></div></div><div class="bv">{texto}</div></div>'


ESTACIONES = [
    (1, "Partir", "Partir el texto", "Tokenizador", "morado", "<b>154 letras</b> → 44 piezas con número", "lee"),
    (2, "Preparar", "Preparar los cuentos", "Datos", "morado", "<b>27.631 cuentos</b> → lotes de 32 trozos", "lee"),
    (3, "Significado", "Dar significado", "Embedding", "azul", "cada pieza → una lista de <b>128 números</b>", "lee"),
    (4, "Contexto", "Leer el contexto", "4 bloques de atención", "azul", "cada palabra <b>mira a las anteriores</b>", "lee"),
    (5, "Apostar", "Apostar", "Salida", "azul", "un porcentaje para cada una de <b>10.000 piezas</b>", "lee"),
    (6, "Nota", "Poner nota", "Pérdida", "naranja", "cuánto falló: <b>4,92</b> de media", "lee"),
    (7, "Aprender", "Aprender", "Gradiente + AdamW", "verde", "<b>3,4 millones</b> de números se ajustan un poco", "entrena"),
    (8, "Escribir", "Escribir", "Generar", "amarillo", "el modelo continúa el texto: <b>30 piezas</b>", "usa"),
    (9, "Examen", "Examinarse", "Evaluar", "amarillo", "duda entre unas <b>24 palabras</b> (perplejidad 23,6)", "usa"),
]

GLOSARIO = [
    ("byte", "Tokenizador", "Byte", "Un número del 0 al 255. El ordenador guarda cada letra como uno o varios bytes: la «g» es 103; una «ñ» son dos.", "g i r l → 103 105 114 108"),
    ("pieza", "Tokenizador", "Pieza (token)", "El trozo de texto que el modelo trata como una unidad: una palabra entera («␣girl»), un trozo («anna») o un signo («.»). El modelo nunca ve letras, solo piezas.", "Once · ␣upon · ␣a · ␣time"),
    ("fusion", "Tokenizador", "Fusión", "Una regla aprendida: «estas dos piezas, si van juntas, se vuelven una». Se aprenden contando qué pareja aparece más en los cuentos.", "␣+t → ␣t\nh+e → he"),
    ("rango", "Tokenizador", "Rango", "El orden en que se aprendió cada fusión. 0 es la primera, la más frecuente en los cuentos.", "␣+t → ␣t  rango 0\nh+e → he   rango 1"),
    ("vocabulario", "Tokenizador", "Vocabulario e id", "Todas las piezas que conoce: 256 bytes + 1 marca de «fin de cuento» + 9.743 fusiones = 10.000. Cada pieza tiene un número fijo, su id.", "␣girl → 473"),
    ("pretoken", "Tokenizador", "Palabra (pretoken)", "Antes de pegar letras, el texto se corta en palabras con una regla fija: cada palabra con su espacio delante y los signos aparte. Nunca se pega el final de una palabra con el principio de otra.", "«time, a» → ␣time · , · ␣a"),
    ("validacion", "Datos", "Entrenamiento y validación", "El 95 % de los cuentos sirve para aprender; el 5 % se guarda aparte y solo se usa para medir. Es como un examen con preguntas que el alumno no ha visto.", "95 % aprender · 5 % medir"),
    ("lote", "Datos", "Lote y ventana", "Un lote son 32 trozos de 128 piezas seguidas, sacados al azar. La ventana (o contexto) es lo máximo que el modelo puede leer de una vez: 128 piezas.", "entrada: Once upon a time\nobjetivo: upon a time ,"),
    ("vector", "Modelo", "Vector", "Una lista de números. Cada pieza se convierte en una lista de 128 números que describe qué es y, tras los bloques, qué ha entendido.", "␣girl → [−0,31 · 0,47 · −0,38 …]"),
    ("parametro", "Modelo", "Parámetro (peso)", "Un número que el modelo aprende. Empiezan al azar y el entrenamiento los ajusta. Este modelo tiene unos 3,4 millones.", "3.413.120 números"),
    ("embedding", "Modelo", "Embedding", "Una tabla con una fila de 128 números por cada una de las 10.000 piezas. Convertir un id en lista de números es leer su fila.", "id 473 → fila 473"),
    ("atencion", "Modelo", "Atención", "La pieza donde cada palabra mira a las anteriores: compara lo que busca con lo que ofrece cada una y se lleva una mezcla de lo que le interesa.", "«She» → 86 % a sí misma …"),
    ("cabeza", "Modelo", "Cabeza", "La atención se hace 4 veces a la vez, cada una con un trozo de la lista de números: así cada cabeza puede buscar una cosa distinta.", "128 = 4 cabezas × 32"),
    ("mascara", "Modelo", "Máscara", "La regla que prohíbe mirar palabras que vienen después. Si no, al entrenar el modelo «copiaría» la respuesta.", "«girl» mira: Once … girl\nno mira: named …"),
    ("bloque", "Modelo", "Bloque", "Una ronda de «mirar a las anteriores» (atención) y «procesar» (SwiGLU), sumando cada vez una corrección. El modelo apila 4.", "x → x + atención → + SwiGLU"),
    ("swiglu", "Modelo", "SwiGLU", "Un pequeño taller para cada palabra: agranda su lista de números, deja pasar unos y frena otros, y la devuelve a su tamaño.", "128 → 384 → 128"),
    ("porcentaje", "Modelo", "Puntuación y porcentaje", "El modelo da una puntuación a cada una de las 10.000 piezas; softmax las convierte en porcentajes que suman 100 %.", "«␣named» → 87 %"),
    ("perdida", "Aprender", "Pérdida", "La nota de cada predicción: 0 si le dio el 100 % a la correcta, y crece cuanto menos le dio (−ln del porcentaje). Entrenar es bajarla.", "87 % → 0,14\n0,0001 % → 14,3"),
    ("gradiente", "Aprender", "Gradiente", "Para cada número del modelo: hacia dónde moverlo para que la nota mejore, y cuánto.", "g = ∂pérdida / ∂peso"),
    ("adamw", "Aprender", "AdamW", "La regla que mueve cada número: recuerda hacia dónde iban sus gradientes y cuánto se movían, y da un paso prudente.", "peso ← peso − lr · m / √v"),
    ("learning-rate", "Aprender", "Learning rate", "El tamaño del paso al corregir. Sube durante los primeros 100 pasos y luego baja despacio.", "0 → 0,001 → 0,0001"),
    ("temperatura", "Usar", "Temperatura", "Un número por el que se dividen las puntuaciones antes de elegir: bajo, el modelo va a lo seguro; alto, se arriesga.", "0,8 por defecto"),
    ("filtros", "Usar", "top-k y top-p", "Filtros que, antes de lanzar el azar, dejan solo las palabras razonables: las k mejores, o las mejores hasta sumar p.", "top-k 40 · top-p 0,9"),
    ("cache", "Usar", "Caché", "Al escribir, guarda lo que el modelo ya calculó de las palabras anteriores para no repetirlo. Mismo texto, más rápido.", "mismo texto, sin repetir cuentas"),
    ("perplejidad", "Medir", "Perplejidad", "e elevado a la pérdida media: se lee como «el modelo duda entre N palabras». Un modelo perfecto tendría 1.", "e^3,16 ≈ 23,6"),
]


def termino(id_, texto=None):
    t = next(g for g in GLOSARIO if g[0] == id_)
    return f'<button class="term" data-t="{id_}">{E(texto or t[2].lower())}</button>'


def bloques(d):
    g = d
    tk, M, EN, G = g["tokenizador"], g["modelo"], g["entrenamiento"], g["generar"]
    T, ids = g["tokens"], g["ids"]
    zs = [i for i, t in enumerate(T) if t == " Z"]
    zset = {i + k for i in zs for k in range(4)}
    out = []

    # ───────────── 1 · Partir ─────────────
    fus = tk["primeras_fusiones"]
    grupos = [fus[0:3], fus[3:6], fus[6:9], fus[9:12]]
    pasos, hechas = [], []
    for k, gr in enumerate(grupos):
        hechas += gr
        filas = "".join(fila(f'<span class="rk">rango {i}</span>', f'{ch(a)} + {ch(b)} → {ch(c, "nueva")}', "on" if i >= len(hechas) - len(gr) else "") for i, (a, b, c) in enumerate(hechas))
        pasos.append({"html": f'<div class="rejilla">{filas}</div>', "fijate": None})
    ult = "".join(fila(f'<span class="rk">rango {tk["fusiones"] - 5 + i}</span>', f'{ch(a)} + {ch(b)} → {ch(c, "nueva")}', "on") for i, (a, b, c) in enumerate(tk["ultimas_fusiones"]))
    pasos.append({"html": f'<div class="rejilla">{filas}</div><div class="puntos">⋮</div>{ult}', "fijate": f"Las primeras fusiones son parejas comunísimas («␣t», «he», «␣the»); las últimas, trozos de palabras raras. En total, <b>{nf(tk['fusiones'])} fusiones</b>: con los 256 bytes y la marca de fin de cuento, un vocabulario de <b>10.000 piezas</b>."})
    out.append({"id": "aprender-fusiones", "estacion": 1, "titulo": "Antes de nada, el tokenizador aprende qué letras juntar",
                "que_es": f"Lee todos los cuentos ({nf(tk['corpus_bytes'] / 1e6, 1)} millones de letras), cuenta qué pareja de piezas vecinas aparece más, la convierte en una pieza nueva (una {termino('fusion')}) y repite.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [],
                "por_que": "Con letras sueltas los textos serían larguísimos; con palabras enteras, cualquier palabra nueva sería imposible de escribir. Las fusiones dan lo mejor de las dos cosas: las palabras comunes acaban en una pieza y las raras se escriben con trozos.",
                "detalle": f"Se hace una sola vez, con {nf(tk['corpus_bytes'])} bytes de {nf(tk['cuentos'])} cuentos. Código: <code>train_bpe</code> y <code>learn_merges</code> en <code>src/llm/tokenizer/bpe.py</code>. Animado línea a línea: <a href=\"codigo-bpe.html\">El código, paso a paso</a>."})

    pre = tk["pretokens"]
    texto = g["texto"]
    pasos = [{"html": f'<div class="frase">{E(texto)}</div>', "fijate": None},
             {"html": chips(pre, ["on" if p.startswith(" ") else "" for p in pre], " "), "fijate": None},
             {"html": chips(pre, ["on" if not p.startswith(" ") and not p[0].isalpha() else "" for p in pre], " "), "fijate": None},
             {"html": chips(pre, sep=" ") + f'<div class="cuenta">{len(pre)} palabras</div>', "fijate": "Cada palabra lleva su espacio delante (␣) y los signos van aparte. A partir de aquí, las letras solo se pegan <b>dentro</b> de cada palabra."}]
    out.append({"id": "cortar", "estacion": 1, "titulo": "El texto se corta en palabras",
                "que_es": f"Una regla fija separa el texto en {termino('pretoken', 'palabras')}: cada una con su espacio delante, y los signos aparte.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [],
                "por_que": "Para que las fusiones trabajen dentro de cada palabra y nunca peguen el final de una con el principio de otra. Además, una palabra que se repite («␣the») se parte una sola vez y se recuerda.",
                "detalle": "La regla es la expresión regular de GPT-2 (<code>pretokenize</code> en <code>src/llm/tokenizer/bpe.py</code>)."})

    variantes = {}
    for palabra in (" girl", " shiny", " Zuzanna"):
        steps = tk["trazas"][palabra]
        lineas = []
        pasos = []
        for k, s in enumerate(steps):
            nueva = "".join(s["fusion"]).replace(" ", "␣") if s["fusion"] else None
            piezas_html = "".join(ch(p.replace("␣", " "), "nueva" if p == nueva else ("hecha" if len(p) > 1 else "")) for p in s["piezas"])
            nota = "letras sueltas: <b>" + str(len(s["piezas"])) + " piezas</b>" if not s["fusion"] else f'se pega <b>{E(s["fusion"][0])} + {E(s["fusion"][1])}</b> · rango {nf(s["rango"])}'
            if k == len(steps) - 1:
                nota += f" · ya no quedan parejas conocidas: <b>{len(s['piezas'])} pieza{'s' if len(s['piezas']) > 1 else ''}</b>"
            lineas.append(fila(f'<span class="rk">{k + 1}</span>', f'<span class="pzs">{piezas_html}</span><span class="nota">{nota}</span>', ""))
            html_ = "".join(l.replace('class="fila "', 'class="fila on"') if j == len(lineas) - 1 else l for j, l in enumerate(lineas))
            html_ += "".join(fila(f'<span class="rk">{j + 1}</span>', '<span class="pzs">' + '<span class="pz fantasma"></span>' * len(steps[j]["piezas"]) + "</span>", "fantasma") for j in range(k + 1, len(steps)))
            fin = k == len(steps) - 1
            fijate = None
            if fin:
                fijate = ("«␣Zuzanna» se queda en <b>4 piezas</b>; «␣girl» y «␣shiny» acaban en una. El tokenizador nunca vio este nombre entero, y ahí es donde el modelo fallará más adelante."
                          if palabra == " Zuzanna" else f"«{vis(palabra)}» es una palabra común: acaba en <b>una sola pieza</b>. Prueba ahora con «␣Zuzanna».")
            pasos.append({"html": html_, "fijate": fijate})
        variantes[vis(palabra)] = pasos
    out.append({"id": "pegar", "estacion": 1, "titulo": "Las letras se van pegando hasta formar piezas",
                "que_es": f"Cada palabra empieza como letras sueltas. En cada vuelta se pega la pareja que el tokenizador aprendió antes: la de {termino('rango')} más bajo.",
                "variantes": variantes, "variante": "␣Zuzanna", "resaltar": sorted(zset),
                "por_que": "Aplicar las fusiones en el mismo orden en que se aprendieron da exactamente las piezas que el modelo vio al entrenar.",
                "detalle": "Los rangos son los de <code>tokenizers/tinystories-10k/merges.txt</code>. Código: <code>Tokenizer.apply_merges</code> en <code>src/llm/tokenizer/tokenizer.py</code>. Animado línea a línea: <a href=\"codigo-apply-merges.html\">El código, paso a paso</a>."})

    tramos = [range(0, 15), range(15, 30), range(30, len(T))]
    pasos = []
    for k, r in enumerate(tramos):
        visibles = set(range(r.stop))
        html_ = '<div class="ids">' + "".join(f'<span class="pzid {"rara" if i in zset else ""} {"on" if i in r else ""}">{E(vis(t))}<small>{ids[i] if i in visibles else ""}</small></span>' for i, t in enumerate(T)) + "</div>"
        pasos.append({"html": html_, "fijate": None if k < 2 else f"<b>{len(T)} piezas</b> para {tk['bytes_texto']} letras. Los dos «Zuzanna» son 4 piezas cada uno (en naranja). Y al revés funciona igual: juntando las piezas de estos números sale el texto idéntico, letra a letra."})
    out.append({"id": "numeros", "estacion": 1, "titulo": "Cada pieza recibe su número",
                "que_es": f"Cada pieza se cambia por su número del {termino('vocabulario')}. Esta lista de números es lo único que el modelo verá.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [],
                "por_que": "El modelo solo sabe hacer cuentas: necesita números, no letras.",
                "detalle": "<code>Tokenizer.encode</code> y <code>decode</code> en <code>src/llm/tokenizer/tokenizer.py</code>. Ids: " + E(" ".join(map(str, ids)))})

    # ───────────── 2 · Preparar ─────────────
    da = g["datos"]
    total = da["train"] + da["val"]
    lote = da["lote"]
    p1 = (barra("para aprender", da["train"], total, f"{nf(da['train'] / 1e6, 1)} millones de piezas", "on") + barra("para medir", da["val"], total, f"{nf(da['val'] / 1e3)} mil piezas"))
    def trozo(b, marcar):
        e_, o_ = lote[b]["entrada"], lote[b]["objetivo"]
        return (fila('<span class="rk">lee</span>', chips(e_, ["on" if marcar else ""] * len(e_))) + fila('<span class="rk">debe adivinar</span>', chips(o_, ["nueva" if marcar else ""] * len(o_))))
    pasos = [{"html": p1, "fijate": None},
             {"html": p1 + '<div class="sep"></div>' + trozo(0, True), "fijate": None},
             {"html": p1 + '<div class="sep"></div>' + trozo(0, False) + '<div class="sep"></div>' + trozo(1, True),
              "fijate": "Lo que debe adivinar es el mismo trozo <b>corrido una pieza</b>: en cada posición, la pieza que venía después. Cada trozo de 128 piezas son 128 preguntas con respuesta."}]
    out.append({"id": "lotes", "estacion": 2, "titulo": "Los cuentos se convierten en preguntas con respuesta",
                "que_es": f"Todos los cuentos se pasan a números una vez. Al entrenar se sacan {termino('lote', 'lotes')} de 32 trozos al azar; el 5 % de los cuentos se guarda aparte, para la {termino('validacion', 'validación')}.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [],
                "por_que": "El modelo aprende adivinando la pieza siguiente en cada posición. Un trozo de texto real ya trae las respuestas: no hace falta que nadie las escriba.",
                "detalle": f"{nf(da['train'])} piezas para aprender y {nf(da['val'])} para medir; {nf(da['bytes_por_token'], 2)} letras por pieza de media. Aquí los trozos se recortan a 16 piezas para que quepan. Código: <code>get_batch</code> en <code>src/llm/training/data.py</code> (<a href=\"codigo-get-batch.html\">paso a paso</a>)."})

    # ───────────── 3 · Significado ─────────────
    emb = M["embedding_primeros"]
    def vec(v):
        return '<span class="vec">' + "".join(f'<span class="cel {"neg" if x < 0 else ""}" style="--a:{min(1, abs(x) / 2):.2f}">{nf(x, 2)}</span>' for x in v[:8]) + '<span class="cel mas">…</span></span>'
    pasos = []
    for k in range(4, 13, 4):
        html_ = "".join(fila(ch(T[i], "on" if i >= k - 4 else ""), vec(emb[i]) + f'<span class="nota">#{ids[i]}</span>') for i in range(k))
        pasos.append({"html": html_, "fijate": None if k < 12 else "Cada pieza tiene su propia lista. Al principio eran números al azar; el entrenamiento los fue ajustando según cómo se usa cada pieza en los cuentos."})
    out.append({"id": "significado", "estacion": 3, "titulo": "Cada pieza se convierte en una lista de números",
                "que_es": f"El modelo tiene una tabla (el {termino('embedding')}) con una fila de 128 números para cada pieza. Convertir un número en {termino('vector', 'lista de números')} es leer su fila.",
                "variantes": {"": pasos}, "variante": "", "resaltar": list(range(12)),
                "por_que": "Un número como 473 no dice nada de «girl». Una lista de 128 números sí puede guardar cómo se usa esa palabra.",
                "detalle": "Se ven los 8 primeros de los 128 números (azul, positivos; rojo, negativos). La tabla tiene 10.000 × 128 = 1.280.000 números, más de un tercio del modelo. Código: <code>Embedding</code> en <code>src/llm/model/layers.py</code> (<a href=\"codigo-embedding.html\">paso a paso</a>)."})

    # ───────────── 4 · Contexto ─────────────
    gi = M["seguir"]["posicion"]
    nombres = ["al empezar", "tras el bloque 1", "tras el bloque 2", "tras el bloque 3", "tras el bloque 4"]
    maxn = max(r[gi] for r in M["normas"])
    pasos = []
    for k in range(5):
        html_ = "".join(barra(nombres[j], M["normas"][j][gi], maxn, nf(M["normas"][j][gi], 1), "on" if j == k else "") for j in range(k + 1))
        pasos.append({"html": f'<div class="cab-esc">La lista de números de «␣girl»: su tamaño</div>' + html_,
                      "fijate": None if k < 4 else f"De {nf(M['normas'][0][gi], 1)} a {nf(M['normas'][4][gi], 1)}: cada bloque le <b>suma</b> información y nada de lo anterior se pierde."})
    out.append({"id": "sumar", "estacion": 4, "titulo": "Cuatro rondas que suman información",
                "que_es": f"La lista de cada palabra pasa por 4 {termino('bloque', 'bloques')}. En cada uno, primero mira a las palabras anteriores y luego lo procesa, y las dos cosas se <b>suman</b> a lo que ya tenía.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [gi],
                "por_que": "Si cada ronda reemplazara la lista, lo del principio se perdería. Al sumar, la lista acumula: qué palabra es, qué tiene alrededor, qué es probable que venga.",
                "detalle": f"Tamaño = ‖x‖ (raíz de la suma de los cuadrados). Correcciones del bloque 1 para «girl»: atención +{nf(M['correcciones'][0]['atencion'][gi], 1)}, {termino('swiglu')} +{nf(M['correcciones'][0]['swiglu'][gi], 1)}. Código: <code>TransformerBlock</code> (<a href=\"codigo-bloque.html\">paso a paso</a>)."})

    she = M["she"]
    A = M["atencion"]

    def pct(p):
        return f"{p * 100:.0f} %"

    def mirada(i, L, h, intro=False, hasta=None):
        """La fila de atención de la pieza i (bloque L, cabeza h) dibujada sobre el propio texto."""
        fila_a = A[L][h][i]
        hasta = min(len(T), hasta or i + 7)
        chips = []
        for j in range(hasta):
            if j > i:
                chips.append(f'<span class="mt fut"><span class="pz">{E(vis(T[j]))}</span><small></small></span>')
                continue
            a = 0 if intro else math.sqrt(fila_a[j])
            p = "" if intro or fila_a[j] < 0.03 else pct(fila_a[j])
            chips.append(f'<span class="mt {"yo" if j == i else ""}"><span class="pz {"osc" if a > .6 else ""}" style="--a:{a:.3f}">{E(vis(T[j]))}</span><small>{p}</small></span>')
        if hasta < len(T):
            chips.append('<span class="mt fut"><span class="pz">…</span><small></small></span>')
        cab = (f'«{E(vis(T[i]))}» va a mirar hacia atrás: puede mirar a estas <b>{i + 1} piezas</b>, ella incluida.' if intro else
               f'<b>Bloque {L + 1}, cabeza {h}</b> · «{E(vis(T[i]))}» reparte su 100 % así:')
        html_ = f'<div class="cab-esc">{cab}</div><div class="mira">{"".join(chips)}</div>'
        if not intro:
            mejores = sorted(range(i + 1), key=lambda j: -fila_a[j])[:3]
            html_ += "".join(barra(ch(T[j]), fila_a[j], 1, pct(fila_a[j]), "on" if k == 0 else "") for k, j in enumerate(mejores))
        html_ += ('<div class="ley-m"><span><i class="lm yo"></i>la que mira</span><span><i class="lm grad"></i>más oscuro, más atención</span>'
                  '<span><i class="lm fut"></i>viene después: no puede mirarla</span></div>')
        return html_

    def mapa(L, h, n, marca):
        m = A[L][h]
        celdas = ['<span class="hq">mira ↓ · a →</span>'] + [f'<span class="hcol">{E(vis(T[j]))}</span>' for j in range(n)]
        for i in range(n):
            celdas.append(f'<span class="hrow {"mar" if i == marca else ""}">{E(vis(T[i]))}</span>')
            for j in range(n):
                v = m[i][j]
                txt = f"{v * 100:.0f}" if j <= i and v >= 0.1 else ""
                celdas.append(f'<span class="hcel {"fut" if j > i else ""} {"mar" if i == marca else ""} {"osc" if math.sqrt(v) > .6 else ""}" style="--a:{0 if j > i else math.sqrt(v):.3f}">{txt}</span>')
        return f'<div class="hm" style="grid-template-columns: 70px repeat({n}, minmax(0, 1fr))">' + "".join(celdas) + "</div>"

    named, anna2 = M["named"], 39
    assert T[named] == " named" and T[anna2] == "anna" and T[she] == " She"
    a_ng1, a_ng2 = A[1][2][named][named - 1], A[3][3][named][named - 1]
    a_au = A[3][2][anna2][37]
    a_sp = A[2][0][she][21]
    a_sz = sum(A[2][0][she][8:12])
    assert a_ng1 > .6 and a_ng2 > .7 and T[37] == "u" and a_au > .6 and T[21] == "." and a_sp > .8 and a_sz < .02
    pasos = [
        {"html": mirada(named, 1, 2, intro=True), "fijate": None},
        {"html": mirada(named, 1, 2), "fijate": f"En el bloque 2, esta cabeza manda el <b>{pct(a_ng1)}</b> de la atención de «␣named» a «␣girl»: «llamada» se refiere a la niña. Así «␣named» se lleva a su lista información de «␣girl»."},
        {"html": mirada(named, 3, 3), "fijate": f"En el bloque 4, otra cabeza hace lo mismo (<b>{pct(a_ng2)}</b>). Nadie le dijo que buscara el sustantivo: cada cabeza aprende sola qué le sirve."},
        {"html": mirada(anna2, 3, 2, hasta=len(T)), "fijate": f"La segunda «anna» mira a «u» (<b>{pct(a_au)}</b>), dos piezas antes: un trozo de su propio nombre, «␣Z·u·z·anna»."},
        {"html": mirada(she, 2, 0), "fijate": f"Cuando una cabeza no encuentra nada útil, deja la atención en un sitio neutro, como el punto «.» (<b>{pct(a_sp)}</b>). A «Zuzanna» casi no llega nada: el modelo es tan pequeño que apenas sabe a quién se refiere «She»."},
        {"html": '<div class="cab-esc"><b>Bloque 2, cabeza 2</b> · todas las palabras a la vez, en porcentaje: cada fila es una palabra mirando hacia atrás</div>' + mapa(1, 2, 12, named),
         "fijate": "La fila marcada es la del paso 2: «␣named» con su 68 % a «␣girl». Cada fila suma 100 %, y el triángulo vacío de la derecha es la máscara: nadie mira hacia delante."},
    ]
    out.append({"id": "mirar", "estacion": 4, "titulo": "Cada palabra mira a las anteriores",
                "que_es": "", "por_que": "",
                "variantes": {"": pasos}, "variante": "", "resaltar": [named, named - 1],
                "detalle": "Hay 16 cabezas (4 bloques × 4 cabezas) y cada una reparte la atención a su manera; aquí se ven cuatro casos reales. Los porcentajes salen del modelo entrenado. Código: <code>MultiHeadSelfAttention</code> (<a href=\"codigo-atencion.html\">la cuenta</a> · <a href=\"codigo-atencion-cabezas.html\">con cabezas</a>)."})

    def lente(rows):
        pasos = []
        for k in range(len(rows)):
            html_ = "".join(fila(f'<span class="rk">{E(r["tras"].replace("bloque", "tras el bloque") if r["tras"] != "Embedding" else "sin bloques")}</span>',
                                 "".join(f'{ch(w)} <span class="nota">{p * 100:.0f} %</span> ' for w, p in r["top"]), "on" if j == k else "") for j, r in enumerate(rows[:k + 1]))
            pasos.append({"html": html_, "fijate": None})
        return pasos
    ln = lente(M["lente_named"])
    ln[-1]["fijate"] = "Sin bloques no sabe nada (su favorita, «␣said», con menos del 1 %). En los bloques 2 y 3 ya sabe que viene un <b>nombre</b> («Tim»), y el bloque 4 lo afina («Lily»). La respuesta correcta era «␣Z…»: un nombre que nunca vio."
    lz = lente(M["lente_z"])
    lz[-1]["fijate"] = "La segunda vez que aparece «␣Z» tampoco adivina la «u»: el modelo todavía no sabe <b>copiar</b> un nombre que ya apareció."
    out.append({"id": "formar", "estacion": 4, "titulo": "La apuesta se va formando ronda a ronda",
                "que_es": "Un truco para mirar dentro: le pedimos al modelo su apuesta a mitad de camino, después de cada bloque, como si terminara ahí.",
                "variantes": {"tras «␣named»": ln, "tras el 2.º «␣Z»": lz}, "variante": "tras «␣named»", "resaltar": [M["named"]],
                "por_que": "Así se ve en qué ronda aparece la idea: cada bloque añade una capa de comprensión sobre la anterior.",
                "detalle": "Se aplica la norma final y la capa de salida al vector de cada ronda («logit lens»). Son las 3 favoritas de las 10.000."})

    # ───────────── 5 · Apostar ─────────────
    P = M["posiciones"]
    elegidas = [0, M["named"] - 1, M["named"], len(P) - 2]
    pasos = []
    for k, i in enumerate(elegidas):
        p = P[i]
        html_ = f'<div class="cab-esc">Tras «{E(vis(p["token"]))}», sus 5 favoritas para la siguiente</div>' + "".join(barra(ch(w, "nueva" if w == p["siguiente"] else ""), pr, max(x[1] for x in p["top"]), f"{pr * 100:.1f} %") for w, pr in p["top"])
        html_ += f'<div class="nota">La que de verdad venía: {ch(p["siguiente"], "nueva")} · le dio un {p["p"] * 100:.{4 if p["p"] < 0.001 else 1}f} % · puesto {nf(p["puesto"])} de 10.000</div>'
        fij = {0: "Tras «Once» apuesta fuerte por «␣upon» y acierta: aprendió cómo empiezan los cuentos.",
               1: "Tras «␣girl», «␣named» (llamada) con un 87 %: acierta con seguridad.",
               2: f"Tras «␣named» espera un nombre conocido («Lily», «Tom»). La correcta, «␣Z», queda en el puesto <b>{nf(P[M['named']]['puesto'])}</b> de 10.000.",
               3: "Al final, tras «␣sad», el punto: «.» con casi la mitad."}[k]
        pasos.append({"html": html_, "fijate": fij})
    out.append({"id": "apostar", "estacion": 5, "titulo": "En cada posición, una apuesta por la palabra siguiente",
                "que_es": f"Al final de los bloques, el modelo da a cada una de las 10.000 piezas un {termino('porcentaje')}: lo probable que es que sea la siguiente. Lo hace en cada posición del texto.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [elegidas[0]],
                "por_que": "Esta es la respuesta del modelo: todo lo anterior sirve para que estos porcentajes sean buenos.",
                "detalle": "Puntuaciones de la capa de salida convertidas con softmax. Código: <code>TransformerLM.forward</code> (<a href=\"codigo-modelo.html\">paso a paso</a>) y <code>softmax</code> (<a href=\"codigo-softmax.html\">paso a paso</a>)."})

    # ───────────── 6 · Nota ─────────────
    PT = P[:-1]
    maxl = max(p["perdida"] for p in PT)
    pasos = []
    cortes = [11, 22, 33, len(PT)]
    for k, c in enumerate(cortes):
        html_ = '<div class="perdidas">' + "".join(f'<div class="pc {"z" if i + 1 in zset else ""} {"on" if (k == 0 or i >= cortes[k - 1]) and i < c else ""}" title="tras «{E(vis(p["token"]))}» → «{E(vis(p["siguiente"]))}»: le dio {p["p"] * 100:.2f} % · nota {nf(p["perdida"], 2)}"><div class="pb" style="height:{(p["perdida"] / maxl * 100) if i < c else 0:.0f}%"></div><span>{E(vis(p["siguiente"]))}</span></div>' for i, p in enumerate(PT)) + "</div>"
        pasos.append({"html": html_, "fijate": None if k < 3 else f"La media es <b>{nf(M['perdida_media'], 2)}</b>. Casi toda la culpa es de las piezas de «Zuzanna» (en naranja): sin ellas, la media bajaría a <b>3,12</b>, la de un cuento normal."})
    out.append({"id": "nota", "estacion": 6, "titulo": "La nota: cuánto le dio a la palabra correcta",
                "que_es": f"Para cada posición, la {termino('perdida', 'pérdida')} mira solo el porcentaje que el modelo dio a la palabra que de verdad venía: casi 0 si acertó con seguridad, alta si le dio poco.",
                "variantes": {"": pasos}, "variante": "", "resaltar": sorted(zset),
                "por_que": "Para mejorar hace falta un único número que diga cuánto se equivoca. Bajar ese número es exactamente lo que hace el entrenamiento.",
                "detalle": f"Pérdida = −ln p. Media de {len(PT)} posiciones = {M['perdida_media']}; e<sup>{nf(M['perdida_media'], 2)}</sup> ≈ {nf(M['perplejidad'], 0)}. Pasa el ratón por una barra para ver su porcentaje. Código: <code>cross_entropy</code> (<a href=\"codigo-perdida.html\">paso a paso</a>)."})

    # ───────────── 7 · Aprender ─────────────
    curva, val = EN["curva"], EN["validacion"]
    def svg(hasta):
        W_, H_, pl, pb = 640, 220, 40, 26
        X = lambda s: pl + s / 702 * (W_ - pl - 10)
        Y = lambda v: 10 + (1 - v / 10) * (H_ - 10 - pb)
        pts = " ".join(f"{X(s):.1f},{Y(l):.1f}" for s, l, _ in curva if s <= hasta)
        vpts = "".join(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="4" class="vp"/>' for s, v in val if s <= hasta)
        ejes = "".join(f'<line x1="{pl}" x2="{W_ - 10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="rej"/><text x="{pl - 6}" y="{Y(v) + 4:.1f}" class="et" text-anchor="end">{v}</text>' for v in (0, 2, 4, 6, 8, 10))
        ejes += "".join(f'<text x="{X(s):.1f}" y="{H_ - 6}" class="et" text-anchor="middle">{s}</text>' for s in (0, 200, 400, 600, 702))
        return f'<svg viewBox="0 0 {W_} {H_}" class="curva">{ejes}<polyline points="{pts}" class="lin"/>{vpts}</svg><div class="leyenda-c"><span class="l1">cada lote</span><span class="l2">cuentos no vistos</span></div>'
    pasos = [{"html": svg(h), "fijate": None} for h in (100, 300, 500)]
    pasos.append({"html": svg(702), "fijate": f"La nota con cuentos que nunca vio baja de <b>{nf(val[0][1], 2)}</b> (adivinar al azar entre 10.000) a <b>{nf(val[-1][1], 2)}</b> en 702 pasos. Que baje con cuentos no vistos demuestra que aprende a escribir, no que memoriza."})
    out.append({"id": "curva", "estacion": 7, "titulo": "Repetido 702 veces, la nota baja",
                "que_es": f"Entrenar es repetir: sacar un lote, ponerle nota y corregir un poco todos los números. Cada 100 vueltas se mide con cuentos que el modelo nunca usa para aprender.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [],
                "por_que": "Cada corrección es diminuta; lo que funciona es repetirla cientos de veces con cuentos distintos.",
                "detalle": f"Lote de 32 × 128, {termino('learning-rate')} máximo 0,001 con 100 pasos de calentamiento y bajada en coseno. Código: <code>train_one_step</code> (<a href=\"codigo-paso-entrenamiento.html\">paso a paso</a>)."})

    EP = EN["paso"]
    a, de = EP["antes"], EP["despues"]
    lineas = [
        ("1", "Calcula la nota con el texto de ejemplo", f"<b>{nf(EP['perdida_antes'], 2)}</b>"),
        ("2", f"Para cada uno de los 3,4 millones de números, hacia dónde moverlo (su {termino('gradiente')})", "3,4 millones de flechas"),
        ("3", "El tamaño total de todas las flechas es 7,5: demasiado. Se frenan todas a la vez", f"× {nf(EP['escala'], 2)}"),
        ("4", f"{termino('adamw', 'AdamW')} recuerda hacia dónde iba cada número y cuánto se movía, y da un paso prudente", "un paso diminuto"),
        ("5", "Un número cualquiera (el primero de la fila de «␣girl») se mueve", f"{nf(a['w'], 6)} → {nf(de['w'], 6)}"),
        ("6", "Todos se mueven así a la vez. Nota con el mismo texto", f"<b>{nf(EP['perdida_antes'], 2)} → {nf(EP['perdida_despues'], 2)}</b>"),
    ]
    pasos = []
    for k in range(len(lineas)):
        html_ = "".join(fila(f'<span class="num-c">{n}</span>', f'<span>{t}</span><span class="valor">{v}</span>', "on" if j == k else "") for j, (n, t, v) in enumerate(lineas[:k + 1]))
        pasos.append({"html": html_, "fijate": None if k < len(lineas) - 1 else "Un solo paso con un solo texto ya baja la nota. El entrenamiento real hace esto 702 veces, cada una con 32 trozos de cuentos distintos."})
    out.append({"id": "paso", "estacion": 7, "titulo": "Un paso de aprendizaje, de cerca",
                "que_es": "Partimos del modelo entrenado y le damos un paso más usando solo el texto de Zuzanna, para ver qué pasa por dentro.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [gi],
                "por_que": "Mover todos los números un poquito en la buena dirección es, literalmente, aprender.",
                "detalle": f"Gradiente del peso seguido: {EP['g_bruto']:.3e} → recortado {a['g']:.3e}. m: {a['m']:.3e} → {de['m']:.3e}; v: {a['v']:.3e} → {de['v']:.3e}; learning rate {EP['lr']:.3e}. Norma total {nf(EP['norma'], 4)}. Páginas: <a href=\"codigo-recorte.html\">el recorte</a> · <a href=\"codigo-adamw.html\">AdamW</a>."})

    # ───────────── 8 · Escribir ─────────────
    pasos_g = G["pasos"]
    pasos = []
    escrito = ""
    for k in range(0, 30, 6):
        trozo = pasos_g[k:k + 6]
        escrito_antes = escrito
        escrito += "".join(s["elegida"] for s in trozo)
        tabla = "".join(fila(ch(s["elegida"], "nueva"), f'<span class="nota">entre {s["quedan"]} posibles · favoritas: ' + ", ".join(f"{E(vis(w))} {p * 100:.0f} %" for w, p in s["top"][:3]) + "</span>") for s in trozo)
        html_ = f'<div class="frase">{E(g["texto"])}<b class="gen">{E(escrito_antes)}</b><b class="gen nueva">{E(escrito[len(escrito_antes):])}</b></div>' + tabla
        pasos.append({"html": html_, "fijate": {0: "Tras «One» solo quedaba <b>una</b> palabra posible («day»); en otras vueltas, decenas. Los filtros dejan fuera las palabras absurdas y el azar elige entre las razonables.", 24: "Gramática correcta y frases de cuento, pero sin un hilo. Con 3,4 millones de números, el modelo aprende la forma antes que la historia."}.get(k)})
    out.append({"id": "escribir", "estacion": 8, "titulo": "El modelo continúa el texto, palabra a palabra",
                "que_es": f"Para escribir, el modelo apuesta, se elige una palabra con algo de azar (con {termino('temperatura')} 0,8 y {termino('filtros', 'filtros')}), se añade al texto y se vuelve a empezar. La {termino('cache', 'caché')} evita repetir cuentas.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [len(T) - 1],
                "por_que": "El modelo solo sabe adivinar una palabra; escribir es repetir eso muchas veces.",
                "detalle": f"Semilla {G['semilla']}, top-k {G['top_k']}, top-p {G['top_p']}. Con caché y sin caché sale exactamente el mismo texto (comprobado). Páginas: <a href=\"codigo-elegir-palabra.html\">elegir</a> · <a href=\"codigo-filtros.html\">filtros</a> · <a href=\"codigo-cache.html\">caché</a>."})

    # ───────────── 9 · Examen ─────────────
    res = d["evaluar"]["results"]
    pasos = []
    for k in range(len(res)):
        html_ = '<div class="cab-esc">Medido con 512 trozos de cuentos que nunca usó para aprender</div>' + "".join(
            barra(f'<span class="rk">paso {r["step"]}</span>', math.log(r["perplexity"]), math.log(10101), f'duda entre ~{nf(r["perplexity"], 0)} · acierta {r["top1"] * 100:.0f} %', "on" if j == k else "") for j, r in enumerate(res[:k + 1]))
        pasos.append({"html": html_, "fijate": None if k < len(res) - 1 else f"Recién nacido dudaba entre <b>~10.000</b> palabras (todo el vocabulario). Al final, entre unas <b>24</b>, y acierta la palabra exacta un {res[-1]['top1'] * 100:.0f} % de las veces. Con el texto de Zuzanna, en cambio, duda entre {nf(M['perplejidad'], 0)}: por el nombre raro."})
    out.append({"id": "examen", "estacion": 9, "titulo": "El examen: cuentos que nunca vio",
                "que_es": f"Se mide igual que la nota, pero con muchos cuentos de {termino('validacion', 'validación')}. Se cuenta como {termino('perplejidad')}: «entre cuántas palabras duda». Y se le pone un examen de 100 palabras tapadas.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [],
                "por_que": "Un texto suelto es una muestra muy pequeña. Con miles de predicciones nunca vistas, el número es fiable y sirve para comparar modelos.",
                "detalle": "Escala logarítmica. top-1: la favorita es la correcta; top-5: está entre sus 5 favoritas (" + ", ".join(f"{r['top5'] * 100:.0f} %" for r in res) + "). Código: <code>perplexity</code> (<a href=\"codigo-perplejidad.html\">paso a paso</a>)."})

    # ───────────── 10 · Cómo se conecta todo ─────────────
    F = M["seguir"]
    traza = tk["trazas"][" girl"]
    cajas = [
        ("morado", "Letras → piezas → número", f"«girl» se pega en {len(traza) - 1} fusiones y es la pieza <b>{ids[gi]}</b>", f"bytes 32 103 105 114 108 → {' → '.join('+'.join(s['fusion']) for s in traza[1:])}"),
        ("azul", "Número → lista de 128 números", f"se lee la fila {ids[gi]} de la tabla", f"x = [{', '.join(nf(v, 3) for v in F['x'])}, …] · tamaño {nf(F['norma_x'], 1)}"),
        ("azul", "Mira a las anteriores (×4 bloques)", "cada cabeza de cada bloque mira a palabras anteriores distintas", "<br>".join(f"bloque {b + 1}: " + ", ".join(f"«{E(vis(t))}» {p * 100:.0f} %" for t, p in zip(F["mira"][b], F["mira_pct"][b])) for b in range(4))),
        ("azul", "Suma información", f"su lista crece de {nf(M['normas'][0][gi], 1)} a {nf(M['normas'][4][gi], 1)}", " → ".join(nf(r[gi], 1) for r in M["normas"])),
        ("azul", "Apuesta", "«␣named» es su favorita entre 10.000", f"puntuación {nf(F['logit'], 3)} → p = e^({nf(F['logit'], 4)} − {nf(F['logsumexp'], 4)}) = {nf(F['p'], 4)}"),
        ("naranja", "Nota de esta posición", f"le dio un 87 %: nota <b>{nf(F['perdida'], 2)}</b>", f"−ln {nf(F['p'], 5)} = {nf(F['perdida'], 4)}"),
        ("naranja", "Nota del texto entero", f"media de {len(PT)} posiciones: <b>{nf(M['perdida_media'], 2)}</b>", "las piezas de «Zuzanna» suben mucho la media"),
        ("verde", "Corrige los números", "gradiente, recorte y AdamW", f"un peso de «girl»: {nf(EP['antes']['w'], 7)} → {nf(EP['despues']['w'], 7)}"),
        ("verde", "La nota baja", f"{nf(EP['perdida_antes'], 2)} → {nf(EP['perdida_despues'], 2)}", "repetido 702 veces: entrenar"),
        ("amarillo", "Escribe", "apuesta, elige con azar, repite", f"«{E(G['texto'].strip()[:60])}…»"),
        ("amarillo", "Se examina", f"duda entre unas {nf(res[-1]['perplexity'], 0)} palabras", f"perplejidad = e^{nf(res[-1]['loss'], 4)} = {nf(res[-1]['perplexity'], 2)}"),
    ]
    pasos = []
    for k in range(len(cajas)):
        html_ = '<div class="cadena">' + "".join(f'<div class="caja c-{c} {"on" if j == k else ""}"><span class="cn">{j + 1}</span><div><b>{t}</b><div>{x}</div><div class="nota mono">{n}</div></div></div>' for j, (c, t, x, n) in enumerate(cajas[:k + 1])) + "</div>"
        pasos.append({"html": html_, "fijate": None if k < len(cajas) - 1 else "Cada paso usa exactamente lo que produjo el anterior. Es la fábrica entera, con una sola palabra."})
    out.append({"id": "conecta", "estacion": 10, "titulo": "Cómo se conecta todo, con una sola palabra",
                "que_es": "Seguimos «girl» → «named», una predicción que el modelo hace bien, desde las letras hasta el número que la corrige, y luego cómo se usa el modelo.",
                "variantes": {"": pasos}, "variante": "", "resaltar": [gi, gi + 1],
                "por_que": "Cada estación se explicó por separado. Aquí se ve que la salida de cada una es justo la entrada de la siguiente.",
                "detalle": "Las fórmulas completas, con todos los decimales, están en el capítulo 16 del libro y en las páginas de «El código, paso a paso»."})
    orden = ["aprender-fusiones", "cortar", "pegar", "numeros", "lotes", "significado", "mirar", "sumar", "formar",
             "apostar", "nota", "paso", "curva", "escribir", "examen", "conecta"]
    out.sort(key=lambda b: orden.index(b["id"]))
    for b in out:
        f = fichas(d)[b["id"]]
        b.update({k: v for k, v in f.items() if k != "mas"})
        if f.get("mas"):
            b["detalle"] = f"<p>{f['mas']}</p>" + b["detalle"]
        del b["que_es"], b["por_que"]
    return out


PREGUNTAS = [
    ("¿Por qué falla «Zuzanna» la segunda vez, si ya la había leído?", "Copiar un nombre raro necesita un truco de atención en dos pasos: una cabeza marca «qué venía después de ␣Z la otra vez» y otra, en un bloque posterior, lo busca y lo copia. Los modelos grandes lo aprenden (se llama <i>cabeza de inducción</i>). El nuestro, con 3,4 millones de números y 15 minutos de entrenamiento, todavía no. Es una de las cosas que esperamos ver en la fase 3, con un modelo más grande."),
    ("¿Por qué tantas cabezas miran a un punto «.»?", "Los porcentajes de la atención tienen que sumar 100 %: aunque una cabeza no encuentre nada útil, tiene que dejar su atención en algún sitio. Muchas aprenden a dejarla en una pieza neutra, como un punto o el inicio, que casi no cambia nada. Pasa incluso en modelos grandes."),
    ("¿El modelo entiende lo que escribe?", "No como una persona. Solo calcula porcentajes con sus números. Que esos porcentajes produzcan cuentos con sentido es lo sorprendente: lo aprendió de 27.631 cuentos, adivinando la palabra siguiente."),
    ("¿Qué falta para que sea como un asistente?", "Hacerlo más grande y entrenarlo con más textos (fase 3), con mejores datos (fase 5) y enseñarle a seguir instrucciones (fase 6). Las piezas son las mismas que en este viaje."),
]

MAPA = [
    (1, "Partir", "src/llm/tokenizer/bpe.py · tokenizer.py", "train_bpe · learn_merges · pretokenize · Tokenizer.encode / decode · apply_merges", [("codigo-bpe.html", "aprender las fusiones"), ("codigo-apply-merges.html", "partir una palabra")]),
    (2, "Preparar", "src/llm/training/data.py · src/llm/data.py", "prepare_token_files · encode_file_in_parallel · get_batch", [("codigo-get-batch.html", "sacar un lote")]),
    (3, "Significado", "src/llm/model/layers.py", "Embedding · Linear", [("codigo-embedding.html", "Embedding"), ("codigo-linear.html", "Linear")]),
    (4, "Contexto", "src/llm/model/attention.py · layers.py · transformer.py", "MultiHeadSelfAttention · scaled_dot_product_attention · RoPE · RMSNorm · SwiGLU · TransformerBlock", [("codigo-atencion.html", "atención"), ("codigo-atencion-cabezas.html", "cabezas"), ("codigo-rmsnorm.html", "RMSNorm"), ("codigo-swiglu.html", "SwiGLU"), ("codigo-bloque.html", "bloque")]),
    (5, "Apostar", "src/llm/model/transformer.py · layers.py", "TransformerLM.forward · softmax", [("codigo-modelo.html", "el modelo"), ("codigo-softmax.html", "softmax")]),
    (6, "Nota", "src/llm/training/loss.py", "cross_entropy", [("codigo-perdida.html", "la pérdida")]),
    (7, "Aprender", "src/llm/training/optimizer.py · loop.py · train.py", "AdamW · cosine_learning_rate · clip_gradient_norm · train_one_step", [("codigo-adamw.html", "AdamW"), ("codigo-learning-rate.html", "learning rate"), ("codigo-recorte.html", "recorte"), ("codigo-paso-entrenamiento.html", "un paso")]),
    (8, "Escribir", "src/llm/model/generation.py · attention.py", "choose_next_token · filter_logits · generate · KVCache", [("codigo-elegir-palabra.html", "elegir"), ("codigo-filtros.html", "filtros"), ("codigo-cache.html", "caché")]),
    (9, "Examen", "src/llm/evaluation.py · evaluate.py", "perplexity · build_cloze_exam · score_cloze_exam", [("codigo-perplejidad.html", "perplejidad")]),
]


def fichas(d):
    """La ficha de cada bloque: problema, qué, entra → sale y para qué. Una frase cada una.

    Las cifras de «entra» y «sale» salen de los datos reales; las que se escriben a mano se comprueban aquí.
    Regla: lo que sale de un bloque entra en el siguiente con las mismas palabras y la misma cifra; lo que
    viene de otro sitio va como «usa…».
    """
    tk, M, EN, G = d["tokenizador"], d["modelo"], d["entrenamiento"], d["generar"]
    res = d["evaluar"]["results"][-1]
    n_letras, n_palabras, n_piezas = len(d["texto"]), len(tk["pretokens"]), len(d["tokens"])
    assert n_letras == tk["bytes_texto"] == 154 and n_palabras == 38 and n_piezas == 44
    assert tk["cuentos"] == 27631 and tk["fusiones"] == 9743 and tk["vocab"] == 10000
    assert d["config"]["d_model"] == 128 and d["ajustes"]["batch_size"] == 32 and d["config"]["context_length"] == 128
    assert d["ids"][M["seguir"]["posicion"]] == 473 and d["paso"] == 702 and G["tokens"] == 30 == len(G["pasos"])
    assert d["evaluar"]["windows"] == 512 and d["evaluar"]["questions"] == 100
    gi = M["seguir"]["posicion"]
    norma0, norma4 = nf(M["normas"][0][gi], 1), nf(M["normas"][4][gi], 1)
    nota, nota_despues = nf(M["perdida_media"], 2), nf(EN["paso"]["perdida_despues"], 2)
    assert nota == nf(EN["paso"]["perdida_antes"], 2)
    posiciones = len(M["posiciones"]) - 1
    letras_corpus = nf(tk["corpus_bytes"] / 1e6, 1)
    cuentos, fus, voc = nf(tk["cuentos"]), nf(tk["fusiones"]), nf(tk["vocab"])
    escrito = G["texto"].strip()
    u = lambda texto: f"usa {texto}"

    return {
        "aprender-fusiones": dict(
            problema="Con letras sueltas los textos serían larguísimos; con palabras enteras, una palabra nueva no se podría escribir.",
            que=f"Cuenta qué pareja de piezas vecinas aparece más en los cuentos, la convierte en una pieza nueva (una {termino('fusion')}) y repite.",
            entra=(f"{cuentos} cuentos", f"{letras_corpus} millones de letras"),
            sale=(f"{fus} fusiones", f"un vocabulario de {voc} piezas · lo usan los pasos 1c y 1d"),
            para_que="Que el texto ocupe pocas piezas y que cualquier texto se pueda escribir."),
        "cortar": dict(
            problema="Sin cortar antes, las fusiones pegarían el final de una palabra con el principio de la siguiente.",
            que=f"Una regla fija separa el texto en {termino('pretoken', 'palabras')}, cada una con su espacio delante y los signos aparte.",
            entra=(f"{n_letras} letras", "el texto que vamos a seguir"),
            sale=(f"{n_palabras} palabras", "lo que entra en el paso 1c"),
            para_que="Tener trozos pequeños e independientes: una palabra repetida, como «␣the», se parte una sola vez."),
        "pegar": dict(
            problema="Hay que partir cada palabra exactamente igual que cuando el modelo aprendió.",
            que=f"En cada vuelta se pega la pareja de piezas de {termino('rango')} más bajo, hasta que no queda ninguna conocida.",
            entra=(f"{n_palabras} palabras, en letras sueltas", f"lo que salió del paso 1b · {u(f'las {fus} fusiones del paso 1a')}"),
            sale=(f"{n_piezas} piezas", "lo que entra en el paso 1d"),
            para_que="Las palabras comunes acaban en una sola pieza y las raras se escriben con trozos: cualquier texto se puede partir.",
            mas="Aplicar las fusiones en el mismo orden en que se aprendieron da exactamente las piezas que el modelo vio al entrenar."),
        "numeros": dict(
            problema="El modelo solo sabe hacer cuentas: necesita números, no letras.",
            que=f"Cada pieza se cambia por su número del {termino('vocabulario', 'vocabulario')}.",
            entra=(f"{n_piezas} piezas", f"lo que salió del paso 1c · {u(f'el vocabulario de {voc} piezas del paso 1a')}"),
            sale=(f"{n_piezas} números", "lo que entra en la estación 3"),
            para_que=f"Tener la lista de {n_piezas} números, que es lo único que el modelo verá."),
        "lotes": dict(
            problema="El modelo aprende adivinando la pieza siguiente, y para eso necesita millones de ejemplos con su respuesta.",
            que=f"Los cuentos pasan a números y salen en {termino('lote', 'lotes')} de 32 trozos al azar; un 5 % queda para la {termino('validacion', 'validación')}.",
            entra=(f"{cuentos} cuentos", f"los mismos del paso 1a · {u('el tokenizador de la estación 1')}"),
            sale=("lotes de 32 trozos", "de 128 piezas cada uno · lo que entra en el paso 7b"),
            para_que="Cada trozo de 128 piezas trae 128 preguntas con su respuesta, sin que nadie tenga que escribirlas.",
            mas="El 95 % de los cuentos sirve para aprender y el 5 % se guarda para medir: es como un examen con preguntas que el alumno no ha visto."),
        "significado": dict(
            problema="Un número como 473 no dice nada de «girl»: es solo su puesto en el vocabulario.",
            que=f"El modelo tiene una tabla (el {termino('embedding')}) con una fila de 128 números por pieza, y cada número lee su fila.",
            entra=(f"{n_piezas} números", f"lo que salió del paso 1d · {u('la tabla del modelo entrenado')}"),
            sale=(f"{n_piezas} listas de 128 números", "lo que entra en el paso 4a"),
            para_que="Una lista de 128 números sí puede guardar cómo se usa cada pieza, y con ella se puede calcular.",
            mas=f"Cada lista es un {termino('vector')}. Convertir un número en su lista no tiene ninguna cuenta: es leer una fila."),
        "mirar": dict(
            problema="Cada lista solo sabe de su propia pieza: «␣named» no sabe que justo antes venía «␣girl».",
            que=f"En la {termino('atencion', 'atención')}, cada palabra reparte el 100 % de su interés entre ella y las anteriores, con 4 {termino('cabeza', 'cabezas')}.",
            entra=(f"{n_piezas} listas de 128 números", "lo que salió de la estación 3"),
            sale=(f"{n_piezas} listas con contexto", "cada una con lo que tomó de las anteriores · lo que entra en el paso 4b"),
            para_que="Es la única pieza donde las palabras se pasan información; cada cabeza aprende sola qué buscar.",
            mas=f"Nunca mira a las palabras que vienen después: lo impide la {termino('mascara', 'máscara')}. Si no, al entrenar copiaría la respuesta."),
        "sumar": dict(
            problema="Una sola mirada no basta, y si cada ronda reemplazara la lista se perdería lo que ya sabía.",
            que=f"Mirar y procesar se repite en 4 {termino('bloque', 'bloques')}, y cada uno suma su corrección a la lista que ya había.",
            entra=(f"{n_piezas} listas con contexto", f"lo que salió del paso 4a · {u('los 4 bloques del modelo entrenado')}"),
            sale=(f"{n_piezas} listas tras 4 bloques", f"la de «␣girl» crece de tamaño {norma0} a {norma4} · lo que entra en el paso 4c"),
            para_que="La lista acumula qué palabra es, qué tiene alrededor y qué es probable que venga después.",
            mas=f"En cada bloque, primero se mira a las anteriores (atención, paso 4a) y luego se procesa cada palabra por separado ({termino('swiglu')}); las dos correcciones se suman."),
        "formar": dict(
            problema="Dentro de los bloques no se ve nada: solo hay listas de números que nadie puede leer.",
            que="Le pedimos al modelo su apuesta tras cada bloque, como si terminara ahí, y miramos sus 3 favoritas.",
            entra=(f"{n_piezas} listas tras 4 bloques", "lo que salió del paso 4b · y las de cada bloque intermedio"),
            sale=(f"{n_piezas} listas tras 4 bloques", "sin cambios: este paso solo mira dentro · lo que entra en la estación 5"),
            para_que="Ver en qué ronda aparece cada idea: primero que viene un nombre, después qué nombre.",
            mas="Las favoritas salen de aplicar a la lista de cada ronda la norma final y la capa de salida de la estación 5."),
        "apostar": dict(
            problema="Todo lo anterior son listas de números; falta convertirlas en una respuesta: qué pieza viene después.",
            que=f"En cada posición, el modelo da a cada una de las {voc} piezas un {termino('porcentaje')} de ser la siguiente.",
            entra=(f"{n_piezas} listas tras 4 bloques", f"lo que salió del paso 4c · {u('la capa de salida del modelo entrenado')}"),
            sale=(f"{n_piezas} apuestas", f"de {voc} porcentajes cada una · lo que entra en la estación 6"),
            para_que="Estos porcentajes son la respuesta del modelo: con ellos se pone nota y con ellos se escribe.",
            mas=f"La última posición no tiene pieza siguiente que comprobar: por eso la nota de la estación 6 usa {posiciones}."),
        "nota": dict(
            problema="Para mejorar hace falta un solo número que diga cuánto se equivoca el modelo.",
            que=f"La {termino('perdida', 'pérdida')} mira solo el porcentaje que el modelo dio a la pieza correcta: casi 0 si acertó, alta si no.",
            entra=(f"{n_piezas} apuestas", f"lo que salió de la estación 5 · {u('la pieza que de verdad venía en cada posición')}"),
            sale=(f"una nota: {nota}", f"la media de {posiciones} posiciones · lo que entra en el paso 7a"),
            para_que="Bajar ese número es exactamente lo que hace el entrenamiento.",
            mas=f"Una nota de 0 sería dar el 100 % a la correcta siempre; adivinar al azar entre {voc} piezas da {nf(math.log(tk['vocab']), 2)}."),
        "paso": dict(
            problema="La nota dice cuánto se equivoca el modelo, pero no qué números cambiar ni cuánto.",
            que=f"El {termino('gradiente')} dice hacia dónde mover cada número, se frenan las flechas demasiado grandes y {termino('adamw', 'AdamW')} da un paso prudente.",
            entra=(f"una nota: {nota}", "lo que salió de la estación 6"),
            sale=("un paso de aprendizaje", f"con el mismo texto, la nota baja a {nota_despues} · lo que entra en el paso 7b"),
            para_que="Mover todos los números un poquito en la buena dirección es, literalmente, aprender.",
            mas="Partimos del modelo ya entrenado y le damos un paso más usando solo el texto de Zuzanna, para ver qué pasa por dentro."),
        "curva": dict(
            problema="Un paso con un solo texto cambia muy poco; para aprender a escribir hace falta repetirlo con muchos cuentos.",
            que=f"Se repite el paso 7a {d['paso']} veces con lotes distintos, y cada 100 se mide con cuentos no vistos.",
            entra=("un paso de aprendizaje", f"lo que salió del paso 7a · {u('los lotes de 32 trozos de la estación 2')}"),
            sale=("el modelo entrenado", f"tras {d['paso']} pasos · lo usan las estaciones 8 y 9"),
            para_que="Que la nota baje también con cuentos que nunca vio: el modelo aprende a escribir, no memoriza.",
            mas=f"Cuentos no vistos: los del 5 % de validación de la estación 2. Su nota pasa de {nf(EN['validacion'][0][1], 2)} a {nf(EN['validacion'][-1][1], 2)}."),
        "escribir": dict(
            problema="El modelo solo sabe adivinar la pieza siguiente, y un texto necesita muchas.",
            que="El modelo apuesta, se elige una pieza con algo de azar, se añade al texto y se vuelve a empezar.",
            entra=(f"{n_piezas} piezas", f"nuestro texto, del paso 1c · {u('el modelo entrenado del paso 7b')}"),
            sale=(f"{G['tokens']} piezas nuevas", f"«{E(escrito[:34])}…»"),
            para_que="Así, un modelo que solo adivina una pieza escribe cuentos enteros.",
            mas=f"Antes de elegir, las puntuaciones se dividen por la {termino('temperatura')} ({nf(G['temperatura'], 1)}) y los {termino('filtros', 'filtros')} dejan solo las razonables; la {termino('cache', 'caché')} evita repetir cuentas."),
        "examen": dict(
            problema="Un texto suelto es una muestra muy pequeña para saber si el modelo de verdad aprendió.",
            que=f"Se pone nota como en la estación 6, pero con 512 trozos de {termino('validacion', 'validación')}, y se cuenta como {termino('perplejidad')}.",
            entra=("512 trozos no vistos", f"del 5 % apartado en la estación 2 · {u('el modelo entrenado del paso 7b')}"),
            sale=(f"duda entre unas {nf(res['perplexity'], 0)} palabras", f"perplejidad {nf(res['perplexity'], 1)} · acierta la palabra exacta un {res['top1'] * 100:.0f} %"),
            para_que="Tener un número fiable para saber si el modelo mejora y para compararlo con otros.",
            mas=f"Además se le pone un examen de {d['evaluar']['questions']} palabras tapadas."),
        "conecta": dict(
            problema="Cada estación se explicó por separado, y cuesta ver cómo encaja una con otra.",
            que="Seguimos «␣girl» → «␣named», una predicción que el modelo hace bien, desde las letras hasta el número que la corrige.",
            entra=None, sale=None,
            para_que="Ver que la salida de cada estación es justo la entrada de la siguiente."),
    }
