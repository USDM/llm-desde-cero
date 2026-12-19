"""Motor de «El código, paso a paso»: traza + piezas de dibujo + escribir la página.

Cada función animada (p02_*.py … p22_*.py) crea una `Traza`, la recorre llamando a `paso(...)`
con el estado que se ve en ese momento (ya dibujado con las piezas de este módulo) y, al final,
comprueba contra la función REAL del repositorio que el resultado coincide. `escribir()` produce
docs/visual/codigo-<slug>.html con la plantilla común scripts/plantillas/visual_codigo_paso.html.
"""

import html as _html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "libro"))
from componentes import fuente  # noqa: E402

PLANTILLA = ROOT / "scripts" / "plantillas" / "visual_codigo_paso.html"
SALIDA = ROOT / "docs" / "visual"
NIVELES = {"linea": 0, "bloque": 1, "seccion": 2}


def vis(texto: str) -> str:
    """El texto de una pieza con el espacio visible (␣) y el salto de línea (⏎)."""
    return texto.replace(" ", "␣").replace("\n", "⏎")


def e(x) -> str:
    return _html.escape(str(x), quote=False)


# ───────────────────────────── piezas de dibujo ─────────────────────────────
def pieza(texto: str, cls: str = "") -> str:
    texto = texto.replace(" ", "␣").replace("\n", "⏎")
    esp = " esp" if texto in ("␣", "⏎") else ""
    return f'<span class="pz{esp} {cls}">{e(texto)}</span>'


def piezas(lista, clases=None, peq=True) -> str:
    clases = clases or [""] * len(lista)
    return '<span class="piezas">' + "".join(pieza(p, ("peq " if peq else "") + c) for p, c in zip(lista, clases)) + "</span>"


def num(x, d=3) -> str:
    """Un número con signo, a la manera de Python (punto decimal)."""
    if x is None:
        return "—"
    if isinstance(x, float) and (x == float("inf") or x == float("-inf")):
        return "−∞" if x < 0 else "+∞"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{d}f}".replace("-", "−")


def factor(x, d=3) -> str:
    """Un número para escribir dentro de una cuenta: los negativos entre paréntesis."""
    return f"({num(x, d)})" if isinstance(x, (int, float)) and x < 0 else num(x, d)


def vector(valores, d=3, marcas=(), nuevas=(), etiquetas=None) -> str:
    """Una fila de celdas; `marcas` en naranja (lo de ahora), `nuevas` en verde (lo ya calculado)."""
    celdas = []
    for i, v in enumerate(valores):
        cls = "par" if i in marcas else ("fus" if i in nuevas else "")
        signo = "neg" if isinstance(v, (int, float)) and v < 0 else ""
        sub = f"<small>{e(etiquetas[i])}</small>" if etiquetas else ""
        celdas.append(f'<span class="celda {cls} {signo}">{num(v, d) if not isinstance(v, str) else e(v)}{sub}</span>')
    return '<span class="vec">' + "".join(celdas) + "</span>"


def matriz(filas, d=3, etiquetas_filas=None, etiquetas_cols=None, marcas=(), nuevas=(), apagadas=()) -> str:
    """Tabla de números. `marcas`/`nuevas`/`apagadas` son conjuntos de (fila, columna)."""
    out = ['<table class="mat">']
    if etiquetas_cols:
        out.append("<tr><th></th>" + "".join(f"<th>{c}</th>" for c in etiquetas_cols) + "</tr>")
    for i, fila in enumerate(filas):
        cab = f"<th>{etiquetas_filas[i]}</th>" if etiquetas_filas else ""
        celdas = []
        for j, v in enumerate(fila):
            cls = "par" if (i, j) in marcas else "fus" if (i, j) in nuevas else "off" if (i, j) in apagadas else ""
            signo = "neg" if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0 else ""
            celdas.append(f'<td class="{cls} {signo}">{num(v, d) if not isinstance(v, str) else e(v)}</td>')
        out.append(f"<tr>{cab}{''.join(celdas)}</tr>")
    out.append("</table>")
    return "".join(out)


def barras(filas, maximo=None) -> str:
    """Filas «etiqueta · barra · valor». Cada fila: dict(etiqueta=html, valor=float, cls='cambia'|'gana'|'', salto=str|None, texto=str)."""
    maximo = maximo or max([abs(f["valor"]) for f in filas] + [1e-9])
    out = []
    for f in filas:
        salto = f'<span class="salto">{e(f["salto"])}</span>' if f.get("salto") else ""
        ancho = max(0.0, min(100.0, abs(f["valor"]) / maximo * 100))
        out.append(f'<div class="fila-r {f.get("cls", "")}">{f["etiqueta"]}<div class="barra-hueco"><div class="barra" style="width:{ancho:.1f}%">{salto}</div></div>'
                   f'<span class="n">{e(f.get("texto", num(f["valor"])))}</span></div>')
    return "".join(out)


def lista(filas) -> str:
    """Filas con marca: dict(html=..., n=..., estado='hecha'|'ahora'|'pend'|'')."""
    out = []
    for f in filas:
        marca = {"hecha": "✓", "ahora": "▸"}.get(f.get("estado", ""), "")
        out.append(f'<div class="fila-p {f.get("estado", "")}"><span class="marca">{marca}</span><span>{f["html"]}</span><span class="n">{e(f.get("n", ""))}</span></div>')
    return "".join(out)


def formula(texto_html: str) -> str:
    return f'<div class="formula">{texto_html}</div>'


def nota(texto_html: str) -> str:
    return f'<div class="nota">{texto_html}</div>'


def etiqueta(texto_html: str) -> str:
    return f'<span class="etiq">{texto_html}</span>'


def vacio(texto: str) -> str:
    return f'<div class="vacio">{e(texto)}</div>'


# ───────────────────────────────── la traza ─────────────────────────────────
class Traza:
    def __init__(self, *, slug, archivo, funcion, ceja, titulo, intro_titulo, intro_texto, efecto_titulo,
                 leyenda=(("par", "lo que mira ahora"), ("fus", "lo ya calculado")), paneles=(("", ""), ("", "")),
                 modo_bloque="Bloque", modo_seccion="Sección", secciones=("Todo",), descripcion=""):
        self.slug, self.archivo, self.funcion = slug, archivo, funcion
        codigo, self.primera_linea = fuente(archivo, funcion)
        self.codigo = codigo.split("\n")
        self.meta = {"ceja": ceja, "titulo": titulo, "intro": {"titulo": intro_titulo, "texto": intro_texto},
                     "efecto_titulo": efecto_titulo, "leyenda": [list(x) for x in leyenda], "paneles": [list(p) for p in paneles],
                     "modos": {"bloque": modo_bloque, "seccion": modo_seccion}, "secciones": list(secciones), "descripcion": descripcion}
        self.eventos = []
        self._vars_previas = {}

    def linea(self, fragmento: str, n: int | None = None) -> int:
        """La línea del código que contiene `fragmento`. Si aparece varias veces, hay que decir cuál (n=0, 1…)."""
        hits = [i for i, l in enumerate(self.codigo) if fragmento in l]
        if n is None and len(hits) > 1:
            raise ValueError(f"{self.funcion}: «{fragmento}» aparece {len(hits)} veces; usa (fragmento, n)")
        n = n or 0
        if not hits or n >= len(hits):
            raise ValueError(f"{self.funcion}: no encuentro la línea «{fragmento}» (aparece {len(hits)} veces)")
        return hits[n]

    def paso(self, linea, titulo, texto, *, fase="", seccion=0, para="linea", efecto="", resultado="",
             vars=(), paneles=("", ""), cambia=(False, False), resumen=None):
        """Un paso. `linea`: fragmento de código (o (fragmento, n)) o índice. `para`: el modo más grueso que se para aquí.
        `vars`: [(nombre, nombre_en_codigo, html)]. `resumen`: {"bloque": (t, x), "seccion": (t, x)} para los modos rápidos."""
        if isinstance(linea, tuple):
            idx = self.linea(*linea)
        elif isinstance(linea, str):
            idx = self.linea(linea)
        else:
            idx = linea
        v = []
        for nombre, codigo, contenido in vars:
            v.append([nombre, codigo, contenido, nombre in self._vars_previas and self._vars_previas[nombre] != contenido])
        self._vars_previas = {nombre: contenido for nombre, _, contenido in vars}
        self.eventos.append({
            "linea": idx, "titulo": titulo, "texto": texto, "fase": fase, "seccion": seccion, "nivel": NIVELES[para],
            "efecto": efecto, "resultado": resultado, "vars": v, "paneles": list(paneles), "cambia": list(cambia),
            "resumen": {k: {"titulo": t, "texto": x} for k, (t, x) in (resumen or {}).items()},
        })

    def escribir(self) -> Path:
        assert self.eventos, "la traza está vacía"
        assert self.eventos[-1]["nivel"] == 2, "el último paso tiene que ser una parada de sección"
        datos = {**self.meta, "archivo": self.archivo, "funcion": self.funcion, "primera_linea": self.primera_linea,
                 "codigo": self.codigo, "eventos": self.eventos}
        salida = SALIDA / f"codigo-{self.slug}.html"
        salida.write_text(PLANTILLA.read_text(encoding="utf-8").replace("__DATOS__", json.dumps(datos, ensure_ascii=False)), encoding="utf-8")
        return salida
