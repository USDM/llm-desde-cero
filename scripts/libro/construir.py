"""Construye el libro: docs/libro/llm-desde-cero.pdf (y su HTML), con todo el proyecto explicado.

1. Lee los números reales de scripts/libro/datos.json (hecho por recoger_datos.py).
2. Dibuja las figuras (figuras.py) y escribe los capítulos (cap_1 … cap_5).
3. Imprime con Chromium dos veces: la primera para saber en qué página cae cada título, la segunda
   con esos números en el índice.

Uso:
    uv run python scripts/libro/recoger_datos.py
    uv run --with matplotlib --with pypdf python scripts/libro/construir.py
Variables: NODE_PATH (carpeta con node_modules/playwright), CHROMIUM (ejecutable), LD_LIBRARY_PATH (si hacen falta librerías).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib
from pypdf import PdfReader

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI))
import cap_5  # noqa: E402
import figuras  # noqa: E402
from componentes import css, e  # noqa: E402
from estaciones import Libro, css_libro, css_web  # noqa: E402

ROOT = AQUI.parent.parent
SALIDA = ROOT / "docs" / "libro"
FUENTES = SALIDA / "fuentes"

LIBRO = None  # se crea en main(): carga el modelo una vez y prepara los bloques de la web


def partes():
    L = LIBRO
    return [
        ("I", "La idea", "Qué hace un modelo de lenguaje, el texto que vamos a seguir y las matemáticas mínimas.", [L.que_es, L.matematicas]),
        ("II", "Leer un texto", "Estaciones 1 a 6: del texto a una nota. Lo que pasa cada vez que el modelo lee.",
         [L.estacion(n) for n in range(1, 7)]),
        ("III", "Aprender", "Estación 7: corregir 3,4 millones de números, 702 veces.", [L.estacion(7)]),
        ("IV", "Usar el modelo", "Estaciones 8 y 9: escribir y examinarse. Y todo conectado, y el orden para construirlo tú.",
         [L.estacion(8), L.estacion(9), L.conecta, L.construyelo]),
        ("V", "Escalar y lo que queda", "La fase 3 en GPU, preparada y ensayada, y el camino hasta un chat.", [cap_5.fase3, cap_5.pendiente]),
        ("VI", "Cómo lo hicimos", "El método: promesas primero, fichas, páginas visuales y certificaciones.", [cap_5.metodologia]),
    ]


def apendices():
    return [cap_5.comandos, LIBRO.mapa_codigo, LIBRO.glosario_nuevo, LIBRO.preguntas_que_quedan]


def preparar_fuentes() -> str:
    origen = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    FUENTES.mkdir(parents=True, exist_ok=True)
    for nombre in ["DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf", "DejaVuSerif-BoldItalic.ttf",
                   "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"]:
        if (origen / nombre).exists():
            shutil.copy(origen / nombre, FUENTES / nombre)
    return str(FUENTES)


def cuerpo(d, f) -> tuple[str, list]:
    """El HTML de todo el libro y la lista de títulos (nivel, texto, marca) para el índice."""
    piezas, titulos, n = [], [], 0
    prologo_titulo, prologo_html = LIBRO.prologo(d, f)
    piezas.append(f'<section class="capitulo"><h1 id="prologo">{e(prologo_titulo)}</h1>{prologo_html}</section>')
    titulos.append(("c", prologo_titulo, prologo_titulo))
    for romano, nombre, resumen, capitulos in partes():
        marca = f"PARTE {romano}"
        piezas.append(f'<section class="parte"><div class="etiqueta">{marca}</div><div class="nombre">{e(nombre)}</div><div class="resumen">{e(resumen)}</div></section>')
        titulos.append(("p", f"Parte {romano} · {nombre}", marca))
        for capitulo in capitulos:
            n += 1
            titulo, html = capitulo(d, f)
            etiqueta = f"CAPÍTULO {n}"
            piezas.append(f'<section class="capitulo"><h1 id="cap{n}"><span class="num">{etiqueta}</span>{e(titulo)}</h1>{html}</section>')
            titulos.append(("c", f"{n}. {titulo}", etiqueta))
            for h2 in re.findall(r"<h2>(.*?)</h2>", html):
                texto = re.sub("<[^>]+>", "", h2)
                titulos.append(("s", texto, texto))
    for apendice in apendices():
        titulo, html = apendice(d, f)
        piezas.append(f'<section class="capitulo"><h1>{e(titulo)}</h1>{html}</section>')
        titulos.append(("c", titulo, titulo))
    return "".join(piezas), titulos


def indice(titulos, paginas) -> str:
    filas = []
    for (nivel, texto, _), pagina in zip(titulos, paginas):
        num = str(pagina) if pagina else ""
        if nivel == "p":
            filas.append(f'<div class="ip">{e(texto)}</div>')
        elif nivel == "c":
            filas.append(f'<div class="ic"><span>{e(texto)}</span><span class="pun"></span><span>{num}</span></div>')
        else:
            filas.append(f'<div class="is"><span>{e(texto)}</span><span class="pun"></span><span>{num}</span></div>')
    return f'<section class="capitulo indice"><h1>Índice</h1>{"".join(filas)}</section>'


def portada(d) -> str:
    return f"""<section class="portada"><div class="arriba"><div class="t1">Un modelo de lenguaje<br>desde cero</div>
<div class="barra"></div><div class="t2">Cómo funciona y cómo se construye, pieza a pieza,<br>con código, dibujos y números reales</div></div>
<div class="abajo">Proyecto llm-desde-cero · las nueve estaciones de la fábrica, explicadas y en código<br>Web: <a href="https://model.urielsdm.com">model.urielsdm.com</a> · Código: <a href="https://github.com/USDM/llm-desde-cero">github.com/USDM/llm-desde-cero</a><br>Edición del {date.today().strftime('%d/%m/%Y')}</div></section>"""


def html_completo(d, f, fuentes, paginas=None) -> str:
    texto, titulos = cuerpo(d, f)
    paginas = paginas or [None] * len(titulos)
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Un modelo de lenguaje desde cero</title>
<style>{css(fuentes)}{css_libro()}{css_web()}</style></head><body>{portada(d)}{indice(titulos, paginas)}{texto}</body></html>""", titulos


def imprimir(html_path: Path, pdf_path: Path) -> None:
    subprocess.run(["node", str(AQUI / "imprimir.mjs"), str(html_path), str(pdf_path)], check=True, env=os.environ)


def buscar_paginas(pdf_path: Path, titulos) -> list:
    """En qué página cae cada título (buscando en orden, sin espacios, a partir del índice)."""
    textos = [re.sub(r"\s+", "", (p.extract_text() or "")) for p in PdfReader(str(pdf_path)).pages]
    paginas, desde = [], 2
    for _, _, marca in titulos:
        aguja = re.sub(r"\s+", "", marca)
        encontrada = next((i for i in range(desde, len(textos)) if aguja in textos[i]), None)
        if encontrada is None:
            paginas.append(None)
            continue
        paginas.append(encontrada + 1)
        desde = encontrada
    return paginas


def main() -> None:
    global LIBRO
    print("Datos del modelo y bloques de la web…", flush=True)
    LIBRO = Libro()
    d = json.loads((AQUI / "datos.json").read_text(encoding="utf-8"))
    print("Figuras…", flush=True)
    f = figuras.todas(d)
    fuentes = preparar_fuentes()
    SALIDA.mkdir(parents=True, exist_ok=True)
    html_path, pdf_path = SALIDA / "libro.html", SALIDA / "llm-desde-cero.pdf"
    html, titulos = html_completo(d, f, fuentes)
    html_path.write_text(html, encoding="utf-8")
    print("Primera impresión (para numerar el índice)…", flush=True)
    imprimir(html_path, pdf_path)
    paginas = buscar_paginas(pdf_path, titulos)
    faltan = [t for t, p in zip(titulos, paginas) if p is None]
    if faltan:
        print("Sin página en el índice:", [t[1] for t in faltan])
    html, _ = html_completo(d, f, fuentes, paginas)
    html_path.write_text(html, encoding="utf-8")
    print("Impresión final…", flush=True)
    imprimir(html_path, pdf_path)
    final = buscar_paginas(pdf_path, titulos)
    if final != paginas:
        print("Aviso: el índice movió páginas; tercera pasada.")
        html, _ = html_completo(d, f, fuentes, final)
        html_path.write_text(html, encoding="utf-8")
        imprimir(html_path, pdf_path)
    print(f"Libro: {pdf_path} · {len(PdfReader(str(pdf_path)).pages)} páginas · {pdf_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
