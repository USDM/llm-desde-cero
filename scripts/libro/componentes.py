"""Piezas de maquetación del libro: estilos de impresión y componentes HTML."""

import ast
import html
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent


def css(font_dir: str) -> str:
    fonts = "".join(
        f"@font-face {{ font-family: '{family}'; src: url('file://{font_dir}/{file}'); font-weight: {weight}; font-style: {style}; }}\n"
        for family, file, weight, style in [
            ("Texto", "DejaVuSerif.ttf", 400, "normal"), ("Texto", "DejaVuSerif-Bold.ttf", 700, "normal"),
            ("Texto", "DejaVuSerif-Italic.ttf", 400, "italic"), ("Texto", "DejaVuSerif-BoldItalic.ttf", 700, "italic"),
            ("Titulo", "DejaVuSans.ttf", 400, "normal"), ("Titulo", "DejaVuSans-Bold.ttf", 700, "normal"),
            ("Codigo", "DejaVuSansMono.ttf", 400, "normal"), ("Codigo", "DejaVuSansMono-Bold.ttf", 700, "normal"),
        ])
    return fonts + "@page { size: A4; margin: 20mm 19mm 20mm 19mm; }\n@scope (html) to (.web) {" + REGLAS + "}"


REGLAS = """
:root { --azul: #257de0; --naranja: #f47230; --aqua: #00a888; --amarillo: #f2a600; --morado: #8a63d2; --tinta: #1e1e1c; --gris: #6b6b66; --borde: #d9d9d3; --suave: #f6f6f3; }
* { box-sizing: border-box; }
html { font-family: 'Texto', serif; font-size: 10.4pt; line-height: 1.52; color: var(--tinta); }
body { margin: 0; }
h1, h2, h3, h4, .titulo { font-family: 'Titulo', sans-serif; line-height: 1.2; }
h1 { font-size: 23pt; margin: 0 0 4mm; color: var(--tinta); }
h1 .num { display: block; font-size: 11pt; color: var(--azul); letter-spacing: .12em; text-transform: uppercase; margin-bottom: 3mm; }
h2 { font-size: 14.5pt; margin: 8mm 0 2.5mm; color: var(--azul); break-after: avoid; }
h3 { font-size: 11.5pt; margin: 5mm 0 2mm; break-after: avoid; }
p { margin: 0 0 2.6mm; text-align: justify; hyphens: auto; }
.capitulo { break-before: page; }
.parte { break-before: page; height: 245mm; display: flex; flex-direction: column; justify-content: center; text-align: center; }
.parte .etiqueta { font-family: 'Titulo'; color: var(--azul); letter-spacing: .25em; text-transform: uppercase; font-size: 11pt; }
.parte .nombre { font-family: 'Titulo'; font-size: 30pt; font-weight: 700; margin: 6mm 0; }
.parte .resumen { font-size: 11.5pt; color: var(--gris); max-width: 120mm; margin: 0 auto; }
.entradilla { font-size: 11.2pt; color: #3a3a37; border-left: 3px solid var(--azul); padding-left: 4mm; margin: 0 0 5mm; }
.mono, code { font-family: 'Codigo', monospace; font-size: 8.9pt; }
code { background: var(--suave); padding: 0 1.2mm; border-radius: 1mm; }
.recuadro { border: 1px solid var(--borde); border-radius: 2.5mm; padding: 3mm 4mm; margin: 3.5mm 0; background: #fbfbf9; break-inside: avoid; }
.recuadro .rt { font-family: 'Titulo'; font-weight: 700; font-size: 8.5pt; letter-spacing: .08em; text-transform: uppercase; color: var(--azul); margin-bottom: 1.5mm; }
.recuadro.frase { border: 2px solid var(--azul); background: #f2f7fd; }
.recuadro.ojo { border-color: var(--naranja); background: #fef6f1; } .recuadro.ojo .rt { color: var(--naranja); }
.recuadro.idea { border-color: var(--aqua); background: #f0faf7; } .recuadro.idea .rt { color: var(--aqua); }
.recuadro p:last-child { margin-bottom: 0; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0; font-size: 8.9pt; break-inside: avoid; }
th { font-family: 'Titulo'; text-align: left; background: var(--suave); border-bottom: 1.5px solid var(--borde); padding: 1.4mm 2mm; font-size: 8.4pt; }
td { border-bottom: 1px solid #ebebe6; padding: 1.2mm 2mm; vertical-align: top; }
td.n, th.n { text-align: right; font-family: 'Codigo'; font-size: 8.5pt; }
.codigo { margin: 3mm 0; } .codigo.corto { break-inside: avoid; } .codigo .archivo { break-after: avoid; }
.codigo .archivo { font-family: 'Codigo'; font-size: 7.8pt; color: var(--gris); margin-bottom: .8mm; }
pre { font-family: 'Codigo', monospace; font-size: 7.9pt; line-height: 1.38; background: #1f2430; color: #e6e6e1; padding: 3mm 3.5mm; border-radius: 2mm; margin: 0; white-space: pre-wrap; word-break: break-word; }
pre .com { color: #9fb6a0; } pre .kw { color: #8fc3ff; } pre .str { color: #f2c27b; }
.explica { margin: 2mm 0 0; padding-left: 5mm; font-size: 9.6pt; }
.explica li { margin-bottom: 1.2mm; }
.figura { margin: 4mm 0; text-align: center; break-inside: avoid; }
.figura svg { max-width: 100%; height: auto; }
.figura .pie { font-size: 8.6pt; color: var(--gris); margin-top: 1.5mm; text-align: center; font-style: italic; }
.cadena { margin: 3mm 0; }
.caja { border: 1.5px solid var(--borde); border-left: 5px solid var(--borde-color, var(--azul)); border-radius: 2mm; padding: 2.2mm 3mm; margin: 0 0 1.6mm; break-inside: avoid; background: #fff; }
.caja .cab { display: flex; justify-content: space-between; align-items: baseline; font-family: 'Titulo'; }
.caja .cab b { font-size: 9.8pt; } .caja .cab .valor { font-family: 'Codigo'; font-size: 8.8pt; font-weight: 700; color: var(--borde-color, var(--azul)); }
.caja .fila { display: grid; grid-template-columns: 26mm 1fr; gap: 2.5mm; margin-top: 1mm; font-size: 9pt; }
.caja .lab { font-family: 'Titulo'; font-size: 6.8pt; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: var(--gris); padding-top: .8mm; }
.caja .formula { font-family: 'Texto'; font-style: normal; background: var(--suave); border-radius: 1mm; padding: .4mm 1.5mm; }
.caja .nums { font-family: 'Codigo'; font-size: 8pt; word-break: break-word; }
.caja .numcaja { display: inline-block; min-width: 5mm; height: 5mm; border-radius: 50%; background: var(--borde-color, var(--azul)); color: #fff; font-size: 7.5pt; text-align: center; line-height: 5mm; margin-right: 1.5mm; }
.flecha { text-align: left; margin: -0.8mm 0 0.6mm 6mm; color: var(--gris); font-size: 9pt; line-height: 1; }
.c-tk { --borde-color: #8a63d2; } .c-fwd { --borde-color: #257de0; } .c-bwd { --borde-color: #f47230; } .c-upd { --borde-color: #00a888; } .c-gen { --borde-color: #c98a00; }
.fabrica { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2.5mm; margin: 4mm 0; }
.estacion { border: 1.5px solid var(--azul); border-radius: 2.5mm; padding: 2.5mm; background: #f5f9fe; font-size: 8.8pt; break-inside: avoid; }
.estacion b { font-family: 'Titulo'; display: block; font-size: 9.6pt; margin-bottom: .8mm; }
.estacion .io { font-family: 'Codigo'; font-size: 7.6pt; color: var(--gris); display: block; margin-top: 1mm; }
.fichas { display: flex; flex-wrap: wrap; gap: 1mm; margin: 2mm 0; }
.ficha { display: inline-block; border: 1px solid var(--borde); border-radius: 1.2mm; padding: .3mm 1.4mm; font-family: 'Codigo'; font-size: 7.8pt; background: #fff; white-space: pre; text-align: center; }
.ficha small { display: block; font-size: 6.4pt; color: var(--gris); }
.ficha.rara { border-color: var(--naranja); background: #fde9df; }
.ficha.nueva { border-color: var(--azul); background: #dfeaf9; }
.vector { display: inline-flex; gap: .6mm; vertical-align: middle; }
.vector span { display: inline-block; width: 11mm; text-align: center; font-family: 'Codigo'; font-size: 7.2pt; border-radius: .8mm; padding: .3mm 0; }
.pila { margin: 4mm auto; width: 120mm; font-family: 'Titulo'; font-size: 9pt; }
.pila .capa { border: 1.5px solid var(--borde); border-radius: 2mm; padding: 1.8mm 3mm; margin: 1.2mm 0; text-align: center; background: #fff; }
.pila .bloque { border: 2px dashed var(--azul); border-radius: 3mm; padding: 1.5mm 3mm 2mm; margin: 2mm 0; background: #f5f9fe; }
.pila .bloque .t { font-size: 8pt; color: var(--azul); font-weight: 700; text-align: center; }
.pila .suma { text-align: center; color: var(--aqua); font-weight: 700; font-size: 9pt; }
.pila .flechita { text-align: center; color: var(--gris); line-height: 1; margin: -.6mm 0; }
.dos { display: grid; grid-template-columns: 1fr 1fr; gap: 4mm; }
.texto-cuento { font-family: 'Texto'; font-style: italic; background: var(--suave); border-radius: 2mm; padding: 2.5mm 3.5mm; margin: 2mm 0; font-size: 9.6pt; break-inside: avoid; }
.glosario dt { font-family: 'Titulo'; font-weight: 700; font-size: 9.6pt; margin-top: 2mm; break-after: avoid; }
.glosario dd { margin: .3mm 0 0 5mm; font-size: 9.6pt; }
.indice { font-family: 'Titulo'; }
.indice .ip { font-weight: 700; color: var(--azul); margin: 4mm 0 1mm; font-size: 10pt; letter-spacing: .06em; text-transform: uppercase; }
.indice .ic { display: flex; align-items: baseline; font-size: 10pt; margin: 1.2mm 0; }
.indice .ic .pun { flex: 1; border-bottom: 1px dotted #aaa; margin: 0 2mm; transform: translateY(-1mm); }
.indice .is { display: flex; font-size: 8.6pt; color: var(--gris); margin: .4mm 0 .4mm 7mm; }
.indice .is .pun { flex: 1; border-bottom: 1px dotted #ccc; margin: 0 2mm; transform: translateY(-1mm); }
.indice a { color: inherit; text-decoration: none; }
.portada { height: 250mm; display: flex; flex-direction: column; justify-content: space-between; }
.portada .arriba { margin-top: 30mm; }
.portada .t1 { font-family: 'Titulo'; font-size: 40pt; font-weight: 700; line-height: 1.05; }
.portada .t2 { font-family: 'Titulo'; font-size: 15pt; color: var(--gris); margin-top: 6mm; }
.portada .barra { height: 3mm; width: 60mm; background: linear-gradient(90deg, var(--azul), var(--aqua), var(--amarillo), var(--naranja)); margin: 10mm 0; border-radius: 2mm; }
.portada .abajo { font-family: 'Titulo'; font-size: 10pt; color: var(--gris); line-height: 1.6; }
.portada .abajo a { color: var(--azul); text-decoration: none; }
.nota { font-size: 8.8pt; color: var(--gris); }
.cols2 { column-count: 2; column-gap: 7mm; }
"""


# ---------------------------------------------------------------- texto
def e(text) -> str:
    return html.escape(str(text), quote=False)


def nf(n, d=0) -> str:
    """Número a la española: 1.234,56."""
    s = f"{n:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pc(p, d=1) -> str:
    return nf(p * 100, d) + " %"


def vis(token: str) -> str:
    return token.replace(" ", "␣").replace("\n", "⏎")


def recuadro(titulo: str, cuerpo: str, clase: str = "") -> str:
    return f'<div class="recuadro {clase}"><div class="rt">{titulo}</div>{cuerpo}</div>'


def frase(cuerpo: str) -> str:
    return recuadro("En una frase", f"<p>{cuerpo}</p>", "frase")


def tabla(cabeceras, filas, numericas=()) -> str:
    th = "".join(f'<th class="{"n" if i in numericas else ""}">{c}</th>' for i, c in enumerate(cabeceras))
    trs = "".join("<tr>" + "".join(f'<td class="{"n" if i in numericas else ""}">{c}</td>' for i, c in enumerate(fila)) + "</tr>" for fila in filas)
    return f"<table><tr>{th}</tr>{trs}</table>"


def figura(svg: str, pie: str) -> str:
    return f'<div class="figura">{svg}<div class="pie">{pie}</div></div>'


def fichas(tokens, ids=None, raras=(), nuevas=()) -> str:
    out = []
    for i, t in enumerate(tokens):
        cls = "rara" if i in raras else ("nueva" if i in nuevas else "")
        sub = f"<small>{ids[i]}</small>" if ids is not None else ""
        out.append(f'<span class="ficha {cls}">{e(vis(t))}{sub}</span>')
    return f'<div class="fichas">{"".join(out)}</div>'


def vector(values, maximo=2.0) -> str:
    cells = []
    for v in values:
        t = min(1, abs(v) / maximo) * 0.85
        base = (37, 125, 224) if v >= 0 else (236, 70, 71)
        rgb = tuple(round(239 + (c - 239) * t) for c in base)
        color = "#fff" if t > 0.55 else "#191919"
        cells.append(f'<span style="background: rgb{rgb}; color: {color}">{"+" if v >= 0 else "−"}{abs(v):.2f}</span>')
    return f'<span class="vector">{"".join(cells)}</span>'


def cadena(pasos) -> str:
    """«Cómo se conecta todo»: cajas con fórmula, números y qué significa."""
    out = []
    for i, (tipo, titulo, valor, formula, numeros, significa) in enumerate(pasos):
        if i:
            out.append('<div class="flecha">↓</div>')
        out.append(f'''<div class="caja c-{tipo}"><div class="cab"><b><span class="numcaja">{i + 1}</span>{titulo}</b><span class="valor">{valor}</span></div>
<div class="fila"><div class="lab">Fórmula</div><div class="formula">{formula}</div></div>
<div class="fila"><div class="lab">Con los números</div><div class="nums">{numeros}</div></div>
<div class="fila"><div class="lab">Qué significa</div><div>{significa}</div></div></div>''')
    return f'<div class="cadena">{"".join(out)}</div>'


# ---------------------------------------------------------------- código
KEYWORDS = r"\b(def|class|return|for|in|if|else|elif|while|with|import|from|as|not|and|or|is|None|True|False|raise|break|continue|lambda|yield|try|except|global)\b"


def resaltar(code: str) -> str:
    out = []
    for line in code.split("\n"):
        hash_at = None
        in_str = None
        for i, ch in enumerate(line):
            if in_str:
                if ch == in_str:
                    in_str = None
            elif ch in "\"'":
                in_str = ch
            elif ch == "#":
                hash_at = i
                break
        body, comment = (line[:hash_at], line[hash_at:]) if hash_at is not None else (line, "")
        # Una sola pasada: cadenas de texto o palabras clave (así una no se mete dentro de la otra).
        def pieza(m):
            if m.group("str"):
                return f'<span class="str">{e(m.group("str"))}</span>'
            return f'<span class="kw">{e(m.group("kw"))}</span>'
        partes, ultimo = [], 0
        for m in re.finditer(r"(?P<str>\"[^\"]*\"|'[^']*')|(?P<kw>" + KEYWORDS + ")", body):
            partes.append(e(body[ultimo:m.start()]) + pieza(m))
            ultimo = m.end()
        body = "".join(partes) + e(body[ultimo:])
        out.append(body + (f'<span class="com">{e(comment)}</span>' if comment else ""))
    return "\n".join(out)


def fuente(path: str, nombre: str, sin_docstring: bool = True) -> str:
    """El código de una función o clase (o método Clase.metodo) tal como está en el repositorio."""
    source = (ROOT / path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.split("\n")
    target = None
    parts = nombre.split(".")
    nodes = tree.body
    for part in parts:
        target = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        nodes = target.body
    start = min([target.lineno] + [d.lineno for d in target.decorator_list]) - 1
    chunk = lines[start:target.end_lineno]
    if sin_docstring and target.body and isinstance(target.body[0], ast.Expr) and isinstance(getattr(target.body[0], "value", None), ast.Constant):
        doc = target.body[0]
        drop = set(range(doc.lineno - 1 - start, doc.end_lineno - start))
        chunk = [l for i, l in enumerate(chunk) if i not in drop]
    indent = min(len(l) - len(l.lstrip()) for l in chunk if l.strip())
    return "\n".join(l[indent:] for l in chunk), target.lineno


def codigo(path: str, nombre: str, explicacion: list[str], sin_docstring: bool = True) -> str:
    code, line = fuente(path, nombre, sin_docstring)
    items = "".join(f"<li>{x}</li>" for x in explicacion)
    corto = " corto" if code.count("\n") < 24 else ""
    return f'<div class="codigo{corto}"><div class="archivo">{path}:{line} · {nombre}</div><pre>{resaltar(code)}</pre></div><ol class="explica">{items}</ol>'


def codigo_libre(titulo: str, code: str, explicacion: list[str] = ()) -> str:
    items = "".join(f"<li>{x}</li>" for x in explicacion)
    return f'<div class="codigo corto"><div class="archivo">{titulo}</div><pre>{resaltar(code)}</pre></div>' + (f'<ol class="explica">{items}</ol>' if items else "")
