"""El libro, ordenado como la web: las nueve estaciones de «La fábrica entera».

Cada bloque del libro es un bloque de la web, en el mismo orden y con las mismas piezas:
  la ficha (Problema · Qué · Entra → Sale · Para qué), el dibujo paso a paso, la capa «Con detalle»
  (formas, fórmula, ejemplo a mano, con tus números, símbolos) y, nuevo en el libro, «Escríbelo en código»:
  la función real del repositorio con la explicación de cada línea que usan las páginas «El código, paso a paso».

Nada se escribe dos veces: los dibujos y las capas salen de scripts/contenido_global.py y
scripts/contenido_detalle.py (los mismos que la web), con los números de scripts/fabrica_detalle.py.
"""

import html
import importlib
import re
import sys
from pathlib import Path

AQUI = Path(__file__).parent
SCRIPTS = AQUI.parent
ROOT = SCRIPTS.parent
for p in (SCRIPTS, SCRIPTS / "codigo_paso"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from componentes import e, fuente, resaltar  # noqa: E402

WEB = "https://model.urielsdm.com/"
COLORES = {"morado": ("#7c4dcc", "#f2ecfb"), "azul": ("#1f5fc4", "#e9f0fc"), "naranja": ("#ef6c00", "#fff1e3"),
           "verde": ("#2e7d32", "#e8f4e9"), "amarillo": ("#c99a06", "#fdf6dc"), "tinta": ("#1d1d1f", "#f0f0f3")}

# Qué función (o funciones) se escribe en cada bloque: el módulo de su página «paso a paso» o, si no tiene, su código con notas.
CODIGO = {
    "aprender-fusiones": [("bpe",)],
    "cortar": [("fuente", "src/llm/tokenizer/bpe.py", "pretokenize",
                ["Una sola línea: la expresión regular de GPT-2 (<code>_GPT2_PRETOKENIZE_REGEX</code>) busca, de izquierda a derecha, "
                 "trozos que sean una terminación («’s», «’ll»…), una palabra con su espacio opcional delante, un número, signos o espacios.",
                 "<code>findall</code> devuelve la lista de trozos en orden. Juntándolos sale el texto original, letra a letra."])],
    "pegar": [("traza", "p02")],
    "numeros": [("fuente", "src/llm/tokenizer/tokenizer.py", "Tokenizer.encode",
                 ["Primero separa los tokens especiales (como <code>&lt;|endoftext|&gt;</code>), que tienen número propio y nunca se parten.",
                  "Cada trozo normal se corta en palabras con <code>pretokenize</code> y cada palabra se codifica con <code>encode_pretoken</code>: "
                  "bytes sueltos → fusiones en orden de rango (paso 1c) → el número de cada pieza en el vocabulario."]),
                ("fuente", "src/llm/tokenizer/tokenizer.py", "Tokenizer.decode",
                 ["Al revés: cada número se cambia por los bytes de su pieza, se pegan todos y se leen como UTF-8. Así sale el texto idéntico."])],
    "lotes": [("traza", "p03")],
    "significado": [("traza", "p04")],
    "mirar": [("traza", "p05"), ("traza", "p09"), ("traza", "p10")],
    "sumar": [("traza", "p06"), ("traza", "p08"), ("traza", "p11")],
    "formar": [],
    "apostar": [("traza", "p07"), ("traza", "p12")],
    "nota": [("traza", "p13")],
    "paso": [("traza", "p16"), ("traza", "p14"), ("traza", "p17")],
    "curva": [("traza", "p15")],
    "escribir": [("traza", "p18"), ("traza", "p19"), ("traza", "p20")],
    "examen": [("traza", "p21")],
}

INTRO_ESTACION = {
    1: "El modelo no sabe leer letras: solo hace cuentas con números. La primera estación convierte el texto en una lista de números, "
       "y lo hace en cuatro pasos: aprender qué letras juntar (una sola vez, con todos los cuentos), cortar el texto en palabras, "
       "pegar las letras de cada palabra hasta formar piezas y, por último, cambiar cada pieza por su número.",
    2: "Para aprender a adivinar la palabra siguiente hacen falta muchísimos ejemplos con su respuesta. Esta estación no toca nuestro "
       "texto: prepara los 27.631 cuentos de entrenamiento y los reparte en lotes. Es una rama aparte que desemboca en la estación 7.",
    3: "Un número suelto, como el 473 de «␣girl», no dice nada de la palabra. Aquí cada número se cambia por una lista de 128 números "
       "que el modelo aprendió: es la primera forma de «significado» que tiene.",
    4: "Hasta aquí cada palabra va por su cuenta. En esta estación las palabras se pasan información: cada una mira a las anteriores "
       "(la atención), lo procesa y lo suma a su lista. Se repite en cuatro bloques. Es el corazón del modelo y la estación más larga.",
    5: "Con las listas ya llenas de contexto, el modelo da su respuesta: para cada posición, un porcentaje para cada una de las 10.000 "
       "piezas del vocabulario. Esa es la apuesta por la palabra siguiente.",
    6: "Para mejorar hace falta saber cuánto se equivoca. La nota (la pérdida) mira solo el porcentaje que el modelo dio a la pieza "
       "que de verdad venía, y hace la media.",
    7: "Aprender es corregir. Con la nota, se calcula hacia dónde mover cada uno de los 3,4 millones de números del modelo y se da un "
       "paso pequeño. Repetido 702 veces con cuentos distintos, eso es entrenar.",
    8: "Con el modelo entrenado, escribir es repetir una apuesta: se elige una pieza con algo de azar, se añade al texto y se vuelve a empezar.",
    9: "Para saber si el modelo es bueno de verdad hay que medirlo con cuentos que nunca vio, y contarlo de una forma que se entienda: "
       "entre cuántas palabras duda.",
}


# ───────────────────────────── estilos ─────────────────────────────
def css_web() -> str:
    """Los estilos de los dibujos y de la capa «Con detalle» de la web, encerrados en .web para que no choquen con los del libro."""
    s = (SCRIPTS / "plantillas" / "visual_global.html").read_text(encoding="utf-8")
    s = s[s.index("<style>") + 7: s.index("</style>")]
    raiz = s[s.index(":root {") + 7: s.index("}", s.index(":root {"))]
    trozos = [s[s.index("/* ── piezas y dibujos ── */"): s.index("/* ── portada ── */")],
              s[s.index("/* ── bloques ── */"): s.index("/* ── final ── */")]]
    capa = s[s.index("/* ── capa «Con detalle» ── */"):]
    trozos.append(capa[: capa.index("@media (max-width: 680px)")])
    cuerpo = "\n".join(trozos)
    return f"""@scope (.web) {{
:scope {{ {raiz} --sans: 'Titulo', sans-serif; --mono: 'Codigo', monospace; font-family: var(--sans); font-size: 14px; line-height: 1.45; zoom: .8; color: var(--tinta); }}
{cuerpo}
.card {{ background: #fff; border-radius: 14px; border: 1px solid #e6e6ea; }}
.fijate {{ max-width: none; }}
.dibujo {{ padding: 14px 16px; break-inside: auto; }}
.fila, .br, .caja, .flin, .hm, .heat, .mira, .perdidas, svg, .fijate, .frase, .pzs, .ids, .rejilla {{ break-inside: avoid; }}
.term {{ font: inherit; font-weight: 600; cursor: default; }}
.csec {{ break-inside: auto; }} .flin, .fcaja, .nitem, .jtabla, .sims {{ break-inside: avoid; }}
.capa {{ margin-top: 6px; }} .capa-cab, .csec h4 {{ break-after: avoid; }}
}}"""


def css_libro() -> str:
    return """
.bloque-libro { margin-top: 2mm; }
.bloque-libro h2 { margin-top: 9mm; }
.titular { font-family: 'Titulo'; font-size: 13pt; font-weight: 700; margin: -1mm 0 3mm; }
.ceja-libro { font-family: 'Titulo'; font-size: 7.6pt; letter-spacing: .1em; text-transform: uppercase; font-weight: 700; margin: 0 0 1mm; }
h3.parte-bloque { break-after: avoid; font-size: 10.5pt; text-transform: uppercase; letter-spacing: .07em; color: var(--gris); margin: 5mm 0 2mm; }
.paso-fig { margin: 2.5mm 0; }
.paso-fig .cab-paso { break-after: avoid; }
.paso-fig .cab-paso { font-family: 'Titulo'; font-size: 8pt; color: var(--gris); margin-bottom: 1mm; }
.ficha-libro { break-inside: avoid; margin: 2mm 0 3mm; }
pre.numerado { counter-reset: none; }
pre.numerado .ln { color: #7d8591; display: inline-block; width: 7mm; text-align: right; margin-right: 3mm; user-select: none; }
.lineas { margin: 2mm 0 3mm; padding-left: 0; list-style: none; font-size: 9.2pt; }
.lineas li { margin: 0 0 1.6mm; display: grid; grid-template-columns: 17mm 1fr; break-inside: avoid; }
.lineas .lnum { white-space: nowrap; font-family: 'Codigo'; font-size: 8pt; color: var(--azul); padding-top: .4mm; }
.lineas .rep { color: var(--gris); font-size: 8.6pt; }
.enlace-anim { font-family: 'Titulo'; font-size: 8.4pt; margin: 1mm 0 4mm; }
.enlace-anim a { color: var(--azul); text-decoration: none; }
.funcion-cab { font-family: 'Titulo'; font-size: 10.5pt; font-weight: 700; margin: 5mm 0 1mm; break-after: avoid; }
.funcion-cab code { font-size: 9.5pt; }
.intro-fun { font-size: 9.6pt; color: #3a3a37; break-after: avoid; }
.mapa-est { width: 100%; }
.mapa-est td:first-child { white-space: nowrap; }
.num-est { display: inline-block; width: 5mm; height: 5mm; border-radius: 50%; color: #fff; text-align: center; font-family: 'Titulo'; font-size: 7.5pt; font-weight: 700; line-height: 5mm; margin-right: 1.5mm; }
.mate { break-inside: avoid; border: 1px solid var(--borde); border-radius: 2.5mm; padding: 3mm 4mm; margin: 3mm 0; }
.mate h3 { margin: 0 0 1.5mm; }
.mate .ej { font-family: 'Codigo'; font-size: 8.4pt; white-space: pre-wrap; background: var(--suave); border-radius: 1.5mm; padding: 1.5mm 2.5mm; margin-top: 2mm; }
.pasos-construir td:nth-child(3) { font-family: 'Codigo'; font-size: 8pt; }
.preguntas dt { font-family: 'Titulo'; font-weight: 700; margin-top: 3mm; }
.preguntas dd { margin: 1mm 0 0 0; }
"""


# ───────────────────────────── piezas ─────────────────────────────
def plano(h: str) -> str:
    """Texto sin etiquetas (para las explicaciones de las trazas)."""
    t = re.sub(r"</(span|div|small|b|i|td|th)>", " ", h)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    return re.sub(r"\s+", " ", t).strip()


def recorta(t: str, n: int = 320) -> str:
    if len(t) <= n:
        return t
    corte = t.rfind(". ", 0, n)
    return t[: corte + 1] if corte > n * 0.5 else t[:n].rsplit(" ", 1)[0] + "…"


def absolutos(h: str) -> str:
    """En el papel no hay «páginas vecinas»: los enlaces relativos de la web (codigo-bpe.html…) pasan a model.urielsdm.com."""
    return re.sub(r'href="(?!https?:|#|mailto:)([^"]+)"', lambda m: f'href="{WEB}{m.group(1)}"', h)


def web(contenido: str, color: str) -> str:
    c, cs = COLORES[color]
    return f'<div class="web" style="--c:{c};--cs:{cs}">{absolutos(contenido)}</div>'


def ficha(b) -> str:
    es = ""
    if b.get("entra"):
        lado = lambda et, x: f'<div class="lado"><span class="lb">{et}</span><b>{x[0]}</b><small>{x[1]}</small></div>'
        es = f'<div class="es">{lado("Entra", b["entra"])}<span class="fl">→</span>{lado("Sale", b["sale"])}</div>'
    return (f'<div class="ficha-libro"><div class="q prob"><span class="lb">Problema</span><p>{b["problema"]}</p></div>'
            f'<div class="q"><span class="lb">Qué</span><p>{b["que"]}</p></div>{es}'
            f'<div class="q paraque"><span class="lb">Para qué</span><p>{b["para_que"]}</p></div></div>')


def pasos_a_imprimir(b) -> list:
    """Qué pasos del dibujo van al papel: el último (que ya lo contiene todo) y los que traen su propio «Fíjate»."""
    if b["id"] == "pegar":
        return [("␣girl", -1), ("␣Zuzanna", -1)]
    if b["id"] == "formar":
        return [(v, -1) for v in b["variantes"]]
    v = b["variante"]
    pasos = b["variantes"][v]
    elegidos = [i for i, p in enumerate(pasos) if p["fijate"] and i != len(pasos) - 1]
    if b["id"] == "mirar":
        elegidos = list(range(1, len(pasos) - 1))
    return [(v, i) for i in elegidos] + [(v, -1)]


def dibujos(b) -> str:
    out = []
    for v, i in pasos_a_imprimir(b):
        pasos = b["variantes"][v]
        k = i % len(pasos)
        p = pasos[k]
        etiqueta = f"Paso {k + 1} de {len(pasos)}" + (f" · {'Palabra' if b['id'] == 'pegar' else 'Mirando'}: {e(v)}" if v else "")
        fij = f'<div class="fijate">{p["fijate"]}</div>' if p["fijate"] else ""
        out.append(f'<div class="paso-fig"><div class="cab-paso">{etiqueta}</div><div class="card dibujo">{p["html"]}{fij}</div></div>')
    return "".join(out)


def listado(codigo_lineas, primera, archivo, funcion) -> str:
    resaltado = resaltar("\n".join(codigo_lineas)).split("\n")
    filas = "\n".join(f'<span class="ln">{primera + i}</span>{linea}' for i, linea in enumerate(resaltado))
    return f'<div class="codigo"><div class="archivo">{e(archivo)}:{primera} · {e(funcion)}</div><pre class="numerado">{filas}</pre></div>'


def explicacion_lineas(codigo_lineas, primera, eventos) -> str:
    """Una entrada por línea del código que la página animada recorre, en el orden en que se ejecuta por primera vez."""
    grupos = {}
    for ev in eventos:
        grupos.setdefault(int(ev["linea"]), []).append(ev)
    items = []
    for linea, evs in grupos.items():
        primero = evs[0]
        texto = recorta(plano(primero["texto"]))
        rep = ""
        if len(evs) > 1:
            resumen = next((r["texto"] for ev in evs for r in (ev.get("resumen") or {}).values() if r.get("texto")), "")
            rep = f' <span class="rep">(se repite {len(evs)} veces{": " + e(recorta(plano(resumen), 200)) if resumen else ""})</span>'
        items.append(f'<li><span class="lnum">línea {primera + linea}</span><span><b>{e(plano(primero["titulo"]))}.</b> {e(texto)}{rep}</span></li>')
    return f'<ul class="lineas">{"".join(items)}</ul>'


_trazas = {}


def traza(clave):
    """La traza de una página «El código, paso a paso»: código, línea de inicio, eventos y presentación."""
    if clave in _trazas:
        return _trazas[clave]
    if clave == "bpe":
        from visual_codigo_bpe import trace
        t = trace()
        r = {"funcion": "learn_merges_naive", "archivo": t["archivo"], "primera": t["primera_linea"], "codigo": t["codigo"], "eventos": t["eventos"],
             "slug": "bpe", "intro": f"Aprende las fusiones de un texto de ejemplo, «{t['texto']}», en {t['rondas']} rondas. Es la versión sencilla; "
                                    "la que entrena el tokenizador de verdad (<code>learn_merges</code>) hace lo mismo pero solo recuenta las parejas que cambian."}
    else:
        modulo = next(p.stem for p in (SCRIPTS / "codigo_paso").glob(f"{clave}_*.py"))
        t = importlib.import_module(modulo).construir()
        r = {"funcion": t.funcion, "archivo": t.archivo, "primera": t.primera_linea, "codigo": t.codigo, "eventos": t.eventos, "slug": t.slug,
             "intro": t.meta["intro"]["texto"]}
    _trazas[clave] = r
    return r


def escribelo(bid) -> str:
    out = []
    for item in CODIGO.get(bid, []):
        if item[0] == "fuente":
            _, archivo, nombre, notas = item
            code, linea = fuente(archivo, nombre)
            out.append(f'<div class="funcion-cab"><code>{e(nombre)}</code></div>' + listado(code.split("\n"), linea, archivo, nombre)
                       + '<ul class="lineas">' + "".join(f"<li><span class=\"lnum\">·</span><span>{n}</span></li>" for n in notas) + "</ul>")
            continue
        t = traza(item[1] if item[0] == "traza" else "bpe")
        # la primera línea de la traza es 0 = la del «def»: su número real es primera_linea
        primera = t["primera"]
        out.append(f'<div class="funcion-cab"><code>{e(t["funcion"])}</code></div><p class="intro-fun">{t["intro"]}</p>'
                   + listado(t["codigo"], primera, t["archivo"], t["funcion"])
                   + explicacion_lineas(t["codigo"], primera, t["eventos"])
                   + f'<div class="enlace-anim">Animado, línea a línea y con estos mismos números: <a href="{WEB}codigo-{t["slug"]}.html">{WEB.replace("https://", "")}codigo-{t["slug"]}.html</a></div>')
    return "".join(out)


# ───────────────────────────── capítulos ─────────────────────────────
class Libro:
    """Reúne los datos una sola vez (como visual_global.py) y da los capítulos nuevos."""

    def __init__(self):
        from contenido_detalle import MATES, NUEVAS, capas
        from contenido_global import ESTACIONES, GLOSARIO, MAPA, PREGUNTAS, bloques
        from fabrica_detalle import compute
        from visual_global import TRADUCCION, etiquetas
        todo = compute()
        self.d = todo["global"]
        if not any(g[0] == "m-vector" for g in GLOSARIO):
            GLOSARIO[:0] = [g[:5] for g in MATES]
            GLOSARIO.extend(NUEVAS)
        self.glosario, self.mates, self.mapa, self.preguntas, self.traduccion = GLOSARIO, MATES, MAPA, PREGUNTAS, TRADUCCION
        self.estaciones = {x[0]: dict(zip(("n", "corto", "nombre", "pieza", "color", "resumen", "momento"), x)) for x in ESTACIONES}
        self.bloques = bloques(self.d)
        etiquetas(self.bloques)
        cs = capas(self.d, todo["juguete"], todo["real"])
        for b in self.bloques:
            b["capa"] = cs.get(b["id"], "")

    # ── prólogo
    def prologo(self, d, f):
        return "Cómo leer este libro", f"""
<p class="entradilla">Este libro explica cómo funciona un modelo de lenguaje y cómo se construye uno, siguiendo un mismo texto
de principio a fin. Está pensado para leerse de tres maneras, y cada una se puede saltar.</p>
<p>Un modelo de lenguaje hace una sola cosa: <b>adivinar la palabra siguiente</b>. Todo lo demás —escribir cuentos, contestar,
resumir— sale de repetir eso. Para verlo por dentro seguimos un texto inventado y difícil a propósito, con un nombre que el
modelo nunca vio, a través de las nueve estaciones de la «fábrica»: partir el texto, preparar los cuentos, darle significado,
leer el contexto, apostar, poner nota, aprender, escribir y examinarse. Todos los números del libro son reales: salen del
modelo que entrenamos (3,4 millones de números, 702 pasos de entrenamiento) y se comprueban contra el código al generar el libro.</p>
<h2>Las tres maneras de leer</h2>
{web('<div class="ficha-libro"><div class="q prob"><span class="lb">Esencial</span><p>La ficha de cada bloque y su dibujo. No hace falta saber matemáticas ni programar.</p></div>'
     '<div class="q"><span class="lb">Con detalle</span><p>Las formas de los datos, la fórmula troceada, un ejemplo con números de juguete para hacer con calculadora y los números reales del modelo.</p></div>'
     '<div class="q paraque"><span class="lb">En código</span><p>La función real del repositorio, con la explicación de cada línea. Con esto se puede escribir el modelo entero.</p></div></div>', "azul")}
<h2>Cómo está hecho cada bloque</h2>
<p>Todos los bloques tienen las mismas partes y en el mismo orden, para que al tercero ya sepas dónde mirar:</p>
{web('<div class="ficha-libro"><div class="q prob"><span class="lb">Problema</span><p>Por qué hace falta este paso, en una frase.</p></div>'
     '<div class="q"><span class="lb">Qué</span><p>Qué hace, en una frase. Las palabras subrayadas están en el glosario del final.</p></div>'
     '<div class="es"><div class="lado"><span class="lb">Entra</span><b>lo que llega</b><small>de qué paso viene</small></div><span class="fl">→</span><div class="lado"><span class="lb">Sale</span><b>lo que produce</b><small>a qué paso va</small></div></div>'
     '<div class="q paraque"><span class="lb">Para qué</span><p>Qué se consigue, en una frase.</p></div></div>', "azul")}
<p>Después viene el dibujo, paso a paso, con un recuadro <b>Fíjate</b> donde está lo importante; luego la capa <b>Con detalle</b>
y, al final, <b>Escríbelo en código</b>. Lo que sale de un bloque entra en el siguiente con las mismas palabras y la misma cifra:
así se sigue el hilo. Cuando un bloque usa algo que no viene del anterior (por ejemplo, el modelo ya entrenado), lo dice con
«usa…».</p>
<h2>La versión que se mueve</h2>
<p>Todo esto existe también como páginas web con los dibujos animados, en <a href="{WEB}">{WEB.replace("https://", "")}</a>:
la fábrica entera en <a href="{WEB}global.html">global.html</a> y cada función animada línea a línea en las páginas
<code>codigo-….html</code> que se citan en cada bloque.</p>
<h2>El código completo</h2>
<p>Todo el código del modelo, las pruebas, los scripts que generan estas páginas y este libro, y la historia de cómo se
construyó, PR a PR, están en <a href="https://github.com/USDM/llm-desde-cero">github.com/USDM/llm-desde-cero</a> (licencia MIT para el código y CC BY 4.0
para el libro y las páginas). Con <code>uv sync</code> y <code>uv run pytest</code> se instala y se comprueba todo.</p>
<h2>Si quieres escribirlo tú</h2>
<p>Lee cada bloque hasta «Escríbelo en código» y escribe esa función antes de pasar al siguiente. El capítulo «Constrúyelo tú»,
al final de la parte IV, da el orden exacto, de la primera función a la última.</p>
"""

    # ── parte I
    def que_es(self, d, f):
        D = self.d
        z = {i + k for i, t in enumerate(D["tokens"]) if t == " Z" for k in range(4)}
        chips = "".join(f'<span class="pz {"rara" if i in z else ""}">{e(t.replace(" ", "␣"))}</span>' for i, t in enumerate(D["tokens"]))
        filas = []
        for n, s in self.estaciones.items():
            c, _ = COLORES[s["color"]]
            momento = {"lee": "cada vez que lee un texto", "entrena": "solo al entrenar", "usa": "con el modelo ya entrenado"}[s["momento"]]
            filas.append(f'<tr><td><span class="num-est" style="background:{c}">{n}</span><b>{e(s["nombre"])}</b></td><td>{e(s["pieza"])}</td><td>{s["resumen"]}</td><td>{momento}</td></tr>')
        cadena = []
        for b in self.bloques:
            if not b.get("entra"):
                continue
            cadena.append(f'<tr><td><b>{b["num"]}</b> · {e(b["corto"])}</td><td><b>{b["entra"][0]}</b><br><span class="nota">{b["entra"][1]}</span></td>'
                          f'<td><b>{b["sale"][0]}</b><br><span class="nota">{b["sale"][1]}</span></td></tr>')
        return "Qué hace un modelo de lenguaje", f"""
<p class="entradilla">Un modelo de lenguaje hace una sola cosa: adivinar la palabra siguiente. En este capítulo, el texto
que vamos a seguir, las nueve estaciones de la fábrica y la cadena entera de lo que entra y sale en cada paso.</p>
<p>Le damos un comienzo, «Once upon a time, a girl named», y el modelo responde con un porcentaje para cada palabra
posible: «␣Lily» 19 %, «␣Tom» 10 %… Si se elige una, se añade al texto y se pregunta otra vez, el modelo escribe. Si se
compara su apuesta con la palabra que de verdad venía, se le puede poner nota y corregirlo: así aprende.</p>
<h2>El texto que vamos a seguir</h2>
{web(f'<div class="card dibujo"><div class="pzs" style="gap:6px">{chips}</div><p style="font-style:italic;color:#6e6e73;margin:10px 0 4px">{e(self.traduccion)}</p>'
     '<p style="margin:0"><b>Es difícil a propósito.</b> «Zuzanna» (en naranja) es un nombre que el modelo nunca vio: verás dónde acierta, dónde falla y por qué.</p></div>', "naranja")}
<h2>Las nueve estaciones</h2>
<p>Las seis primeras pasan <b>cada vez</b> que el modelo lee un texto; la séptima solo al entrenar; las dos últimas, con el
modelo ya entrenado. Cada estación es un capítulo de este libro.</p>
<table class="mapa-est"><tr><th>Estación</th><th>Pieza</th><th>Qué entra y qué sale</th><th>Cuándo</th></tr>{"".join(filas)}</table>
<h2>La cadena entera</h2>
<p>Cada bloque del libro dice qué recibe y qué produce. Leída de arriba abajo, esta tabla es el modelo entero:</p>
<table><tr><th>Bloque</th><th>Entra</th><th>Sale</th></tr>{"".join(cadena)}</table>
"""

    def matematicas(self, d, f):
        partes = []
        for id_, _cat, termino, definicion, ej, dibujo in self.mates:
            partes.append(f'<div class="mate"><h3>{e(termino)}</h3>{web(dibujo, "azul")}<p>{e(definicion)}</p><div class="ej">{e(ej)}</div></div>')
        return "Matemáticas mínimas", f"""
<p class="entradilla">Siete ideas bastan para seguir todas las fórmulas del libro. Ninguna pide más que sumar, multiplicar
y una calculadora con las teclas eˣ y ln.</p>
<p>Las fórmulas del libro siempre van troceadas en líneas cortas, cada una con una frase que dice qué hace, y con un ejemplo
de números pequeños («de juguete») que se puede seguir a mano. Si una letra no te suena, está en el apartado «Símbolos»
de su bloque.</p>
{"".join(partes)}
"""

    # ── las estaciones
    def estacion(self, n):
        def capitulo(d, f):
            s = self.estaciones[n]
            color = s["color"]
            bloques = [b for b in self.bloques if b["estacion"] == n]
            out = [f'<p class="entradilla">{INTRO_ESTACION[n]}</p>']
            for b in bloques:
                c, _ = COLORES[color]
                titulo = f'{b["num"]} · {b["corto"]}'
                partes = [f'<section class="bloque-libro"><h2>{e(titulo)}</h2><p class="titular">{e(b["titulo"])}</p>',
                          web(ficha(b), color),
                          '<h3 class="parte-bloque">Cómo, paso a paso</h3>', web(dibujos(b), color)]
                if b["capa"]:
                    partes += ['<h3 class="parte-bloque">Con detalle</h3>', web(f'<div class="capa">{b["capa"]}</div>', color)]
                codigo = escribelo(b["id"])
                if codigo:
                    partes += ['<h3 class="parte-bloque">Escríbelo en código</h3>', codigo]
                partes.append("</section>")
                out.append("".join(partes))
            return f"Estación {n} · {s['nombre']}", "".join(out)
        return capitulo

    def conecta(self, d, f):
        b = next(x for x in self.bloques if x["id"] == "conecta")
        ultimo = b["variantes"][b["variante"]][-1]
        from cap_conecta import cajitas
        _, cajas = cajitas(d, f)
        return "Cómo se conecta todo", f"""
<p class="entradilla">Cada estación se explicó por separado. Aquí, una sola predicción que el modelo hace bien —tras «␣girl»
viene «␣named»— recorre la fábrica entera, desde las letras hasta el número que la corrige.</p>
{web(ficha(b), "tinta")}
{web(f'<div class="card dibujo">{ultimo["html"]}<div class="fijate">{ultimo["fijate"]}</div></div>', "tinta")}
<h2>Las 18 cajitas</h2>
<p>La misma cadena con su fórmula, la fórmula con los números reales y qué significa cada paso.</p>
{cajas}
"""

    def construyelo(self, d, f):
        filas, k = [], 0
        for b in self.bloques:
            for item in CODIGO.get(b["id"], []):
                k += 1
                if item[0] == "fuente":
                    archivo, nombre = item[1], item[2]
                    pagina = "—"
                else:
                    t = traza(item[1] if item[0] == "traza" else "bpe")
                    archivo, nombre, pagina = t["archivo"], t["funcion"], f'codigo-{t["slug"]}.html'
                filas.append(f"<tr><td>{k}</td><td>{b['num']} · {e(b['corto'])}</td><td>{e(nombre)}</td><td>{e(archivo)}</td><td>{e(pagina)}</td></tr>")
        return "Constrúyelo tú", f"""
<p class="entradilla">El orden para escribir el modelo entero tú mismo: las mismas funciones del libro, de la primera a la
última, cada una apoyada solo en las anteriores.</p>
<p>Escribe cada función mirando su bloque: la ficha dice qué tiene que hacer, «Con detalle» da la fórmula y un ejemplo de
juguete para comprobarla a mano, y «Escríbelo en código» la versión del repositorio con cada línea explicada. Antes de
seguir, comprueba que tu versión da los mismos números que el ejemplo de juguete. En el repositorio, cada función tiene sus
pruebas en <code>tests/</code>: <code>uv run pytest</code> las pasa todas.</p>
<table class="pasos-construir"><tr><th>#</th><th>Bloque</th><th>Función</th><th>Archivo</th><th>Animada en</th></tr>{"".join(filas)}</table>
<p>Lo que falta para tener un programa completo son las piezas de alrededor, que ya están escritas y se explican en el
apéndice de comandos: preparar los datos (<code>python -m llm.data</code>), entrenar (<code>python -m llm.train</code>),
generar (<code>python -m llm.generate</code>) y evaluar (<code>python -m llm.evaluate</code>).</p>
"""

    # ── apéndices
    def mapa_codigo(self, d, f):
        filas = []
        for n, nombre, archivos, funciones, paginas in self.mapa:
            enlaces = " · ".join(f'<a href="{WEB}{h}">{e(t)}</a>' for h, t in paginas)
            filas.append(f"<tr><td><b>{n}. {e(nombre)}</b></td><td><code>{e(archivos)}</code></td><td>{e(funciones)}</td><td>{enlaces}</td></tr>")
        return "Apéndice B — Mapa del código", f"""
<p>Dónde vive cada estación en el repositorio y su página animada en {WEB.replace("https://", "")}.</p>
<table><tr><th>Estación</th><th>Archivos</th><th>Funciones</th><th>Paso a paso</th></tr>{"".join(filas)}</table>
"""

    def glosario_nuevo(self, d, f):
        import unicodedata
        llave = lambda s: unicodedata.normalize("NFD", s.lower()).encode("ascii", "ignore").decode()
        cats = []
        for g in self.glosario:
            if g[1] not in cats:
                cats.append(g[1])
        out = []
        for c in cats:
            entradas = sorted((g for g in self.glosario if g[1] == c), key=lambda g: llave(g[2]))
            out.append(f"<h2>{e(c)}</h2><dl class='glosario'>" + "".join(
                f"<dt>{e(g[2])}</dt><dd>{e(g[3])} <span class='nota'>Ej.: {e(g[4]).replace(chr(10), ' · ')}</span></dd>" for g in entradas) + "</dl>")
        return "Apéndice C — Glosario", '<p class="entradilla">Cada término subrayado del libro, en una frase y con un ejemplo, agrupado como en la web.</p>' + "".join(out)

    def preguntas_que_quedan(self, d, f):
        return "Apéndice D — Preguntas que quedan", '<dl class="preguntas">' + "".join(f"<dt>{e(p)}</dt><dd><p>{r}</p></dd>" for p, r in self.preguntas) + "</dl>"
