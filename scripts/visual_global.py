"""Genera docs/visual/global.html («La fábrica entera») y docs/visual/mapa-codigo.html.

Usa los números REALES de scripts/fabrica_global.py (modelo entrenado de runs/tiny). El contenido
(estaciones, bloques paso a paso, diccionario) vive en scripts/contenido_global.py; la plantilla
scripts/plantillas/visual_global.html solo enseña los pasos ya dibujados.

Uso:  uv run python scripts/visual_global.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from contenido_global import ESTACIONES, GLOSARIO, MAPA, PREGUNTAS, E, bloques, vis  # noqa: E402
from contenido_detalle import MATES, NUEVAS, capas  # noqa: E402
from fabrica_detalle import compute  # noqa: E402

TEMPLATES = Path(__file__).parent / "plantillas"
SALIDA = Path(__file__).parent.parent / "docs" / "visual"

CORTOS = {
    "aprender-fusiones": "Aprender las fusiones", "cortar": "Cortar en palabras", "pegar": "Pegar letras",
    "numeros": "Poner número a cada pieza", "lotes": "Preparar los lotes", "significado": "Dar significado",
    "sumar": "Cuatro rondas", "mirar": "Mirar a las anteriores", "formar": "La apuesta se forma",
    "apostar": "Apostar", "nota": "Poner nota", "curva": "La nota baja", "paso": "Un paso, de cerca",
    "escribir": "Escribir", "examen": "Examinarse", "conecta": "Cómo se conecta todo",
}

TRADUCCION = ("«Érase una vez una niña llamada Zuzanna que encontró una llave brillante bajo el viejo roble. "
              "Corrió a casa a enseñársela a su mamá, pero la llave ya no estaba. Zuzanna se puso muy triste.»")


def etiquetas(lista):
    """1a, 1b… cuando una estación tiene varios bloques; solo el número si tiene uno."""
    por_est = {}
    for b in lista:
        por_est.setdefault(b["estacion"], []).append(b)
    for est, bs in por_est.items():
        for k, b in enumerate(bs):
            b["num"] = "" if est == 10 else (f"{est}{'abcd'[k]}" if len(bs) > 1 else str(est))
            b["paso_de"] = [k + 1, len(bs)]
            b["corto"] = CORTOS[b["id"]]


def mapa_codigo(version):
    filas = []
    for n, nombre, archivos, funciones, paginas in MAPA:
        enlaces = " · ".join(f'<a href="{h}">{E(t)}</a>' for h, t in paginas)
        filas.append(f'<div class="fila"><span class="n e{n}">{n}</span><div><b>{E(nombre)}</b><code>{E(archivos)}</code>'
                     f'<div class="fn">{E(funciones)}</div><div class="ln">Paso a paso: {enlaces}</div></div></div>')
    return (TEMPLATES / "visual_mapa_codigo.html").read_text(encoding="utf-8").replace("__FILAS__", "".join(filas)).replace("__VERSION__", version)


if __name__ == "__main__":
    todo = compute()
    d = todo["global"]
    # El diccionario: «Matemáticas mínimas» primero, y las ideas de la versión original que faltaban.
    GLOSARIO[:0] = [g[:5] for g in MATES]
    GLOSARIO.extend(NUEVAS)
    dibujos = {g[0]: g[5] for g in MATES}
    lista = bloques(d)
    etiquetas(lista)
    por_bloque = capas(d, todo["juguete"], todo["real"])
    for b in lista:
        b["capa"] = por_bloque.get(b["id"], "")
    assert all(b["capa"] for b in lista if b["id"] != "conecta"), "falta la capa de algún bloque"
    z = {i + k for i, t in enumerate(d["tokens"]) if t == " Z" for k in range(4)}
    datos = {
        "tokens": [vis(t) for t in d["tokens"]], "raras": sorted(z),
        "estaciones": [dict(zip(("n", "corto", "nombre", "pieza", "color", "resumen", "momento"), e)) for e in ESTACIONES],
        "bloques": lista,
        "glosario": [{**dict(zip(("id", "cat", "termino", "def", "ej"), g)), "dibujo": dibujos.get(g[0], "")} for g in GLOSARIO],
        "preguntas": [list(p) for p in PREGUNTAS],
        "traduccion": TRADUCCION,
        "paso": d["paso"],
    }
    html = (TEMPLATES / "visual_global.html").read_text(encoding="utf-8").replace("__DATOS__", json.dumps(datos, ensure_ascii=False).replace("</", "<\\/"))
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "global.html").write_text(html, encoding="utf-8")
    (SALIDA / "mapa-codigo.html").write_text(mapa_codigo(f"paso {d['paso']}"), encoding="utf-8")
    print(f"Escrito {SALIDA / 'global.html'} ({len(lista)} bloques) y {SALIDA / 'mapa-codigo.html'}")
