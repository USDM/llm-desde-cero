"""9 · scaled_dot_product_attention: puntuar, tapar el futuro, repartir y mezclar."""

import math
import sys

import torch
from motor import Traza, factor, formula, matriz, num, piezas, vector

sys.path.insert(0, "scripts")
from visual_atencion import export  # noqa: E402

from llm.model.attention import causal_mask, scaled_dot_product_attention


def construir() -> Traza:
    A = export("Once upon a time")
    W = [w.strip() for w in A["palabras"]]
    n, H = len(W), 0
    q, k, v = A["q_girada"][H], A["k_girada"][H], A["v"][H]
    d = len(q[0])
    S = [[sum(a * b for a, b in zip(q[i], k[j])) / math.sqrt(d) for j in range(n)] for i in range(n)]
    M = [[S[i][j] if j <= i else float("-inf") for j in range(n)] for i in range(n)]
    P = [[(math.exp(M[i][j] - max(M[i][:i + 1])) / sum(math.exp(x - max(M[i][:i + 1])) for x in M[i][:i + 1])) if j <= i else 0.0 for j in range(n)] for i in range(n)]
    O = [[sum(P[i][j] * v[j][c] for j in range(n)) for c in range(d)] for i in range(n)]
    real = scaled_dot_product_attention(torch.tensor([q]), torch.tensor([k]), torch.tensor([v]), causal_mask(n))[0].tolist()
    assert all(abs(a - b) < 1e-5 for r1, r2 in zip(real, O) for a, b in zip(r1, r2)), "no coincide con scaled_dot_product_attention"
    t = Traza(slug="atencion", archivo="src/llm/model/attention.py", funcion="scaled_dot_product_attention",
              ceja="La atención · paso a paso", titulo="Cómo cada palabra mira a las anteriores",
              intro_titulo="Pulsa «Siguiente» para ver la atención de «Once upon a time»",
              intro_texto="Cada palabra tiene una consulta (q, «qué busco»), una clave (k, «cómo me encuentran») y un valor (v, «qué entrego»). Vemos una cabeza de un modelo en miniatura: vectores de 2 números, ya girados por RoPE.",
              efecto_titulo="Las palabras", leyenda=(("par", "la palabra que mira ahora"), ("fus", "a las que puede mirar")),
              paneles=(("La tabla de la atención", "Filas: la palabra que mira. Columnas: a la que mira."), ("Consultas, claves y valores", "Los vectores de entrada (cabeza 0).")),
              modo_bloque="Palabra", modo_seccion="Etapa", secciones=("Puntuar", "Tapar el futuro", "Repartir", "Mezclar"),
              descripcion="Vas a ver la cuenta que permite a cada palabra usar lo que dijeron las anteriores.")
    entradas = "".join(f'<div style="margin:3px 0">{piezas([w])} q {vector(q[i])} k {vector(k[i])} v {vector(v[i])}</div>' for i, w in enumerate(W))
    tira = lambda i=None: piezas(W, ["par" if j == i else ("fus" if i is not None and j < i else "") for j in range(n)], peq=False)
    vs = lambda **x: [("Dimensión", "head_dim", str(d)), ("Mira", "consulta", x.get("q", "")), ("Fila", "scores[i]", x.get("f", ""))]
    t.paso("head_dim = queries.shape[-1]", f"Cada vector tiene {d} números", f"Se apunta el tamaño para dividir por √{d} = {math.sqrt(d):.3f}: así las puntuaciones no crecen al crecer los vectores.",
           fase="Puntuar", seccion=0, efecto=tira(), vars=vs(), paneles=('<div class="vacio">Aún no hay puntuaciones.</div>', entradas))
    for i, w in enumerate(W):
        cuentas = "<br>".join(f"«{W[j]}»: ({factor(q[i][0])}·{factor(k[j][0])} + {factor(q[i][1])}·{factor(k[j][1])}) / {math.sqrt(d):.3f} = <b>{num(S[i][j])}</b>" for j in range(n))
        t.paso("scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_dim)", f"«{w}» compara su consulta con todas las claves",
               f"Multiplica número a número la consulta de «{w}» por cada clave y suma: cuanto más alto, más «encaja».<br>" + cuentas,
               fase="Puntuar", seccion=0, para="seccion" if i == n - 1 else "bloque", efecto=tira(i), vars=vs(q=vector(q[i]), f=vector(S[i], d=2)),
               paneles=(matriz([r if r_i <= i else [""] * n for r_i, r in enumerate(S)], etiquetas_filas=W, etiquetas_cols=W, marcas={(i, j) for j in range(n)}), entradas), cambia=(True, False),
               resumen={"seccion": ("Todas las puntuaciones", f"Cada consulta contra cada clave, dividido por √{d}: una tabla de {n} × {n}.")})
    t.paso("scores = scores.masked_fill(~mask, float(\"-inf\"))", "Tapa el futuro con −∞",
           "Ninguna palabra puede mirar a las que vienen después: esas casillas pasan a −∞. Así, al entrenar, el modelo no puede «copiar» la respuesta.",
           fase="Tapar", seccion=1, para="seccion", efecto=tira(), vars=vs(),
           paneles=(matriz(M, etiquetas_filas=W, etiquetas_cols=W, apagadas={(i, j) for i in range(n) for j in range(n) if j > i}), entradas), cambia=(True, False))
    for i, w in enumerate(W):
        t.paso("attention_weights = softmax(scores, dim=-1)", f"«{w}» reparte su atención: suma 100 %",
               f"softmax convierte su fila en porcentajes (e<sup>−∞</sup> = 0 para el futuro): " + " · ".join(f"«{W[j]}» {P[i][j] * 100:.1f} %" for j in range(i + 1)) + ".",
               fase="Repartir", seccion=2, para="seccion" if i == n - 1 else "bloque", efecto=tira(i), vars=vs(q=vector(q[i]), f=vector([f"{x * 100:.1f}%" for x in P[i]])),
               paneles=(matriz([[f"{x * 100:.1f}%" if j <= r_i else "0" for j, x in enumerate(r)] if r_i <= i else [num(x, 3) if j <= r_i else "−∞" for j, x in enumerate(M[r_i])] for r_i, r in enumerate(P)],
                               etiquetas_filas=W, etiquetas_cols=W, marcas={(i, j) for j in range(i + 1)}, nuevas={(r, j) for r in range(i) for j in range(r + 1)}, apagadas={(r, j) for r in range(n) for j in range(n) if j > r}), entradas), cambia=(True, False),
               resumen={"seccion": ("Los porcentajes", "Cada fila suma 100 %. Sin entrenar, se reparte casi igual: el modelo aún no sabe a quién mirar.")})
    for i, w in enumerate(W):
        cuenta = " + ".join(f"{P[i][j]:.3f}·{vector(v[j], d=2)}" for j in range(i + 1))
        t.paso("return attention_weights @ values", f"«{w}» se lleva la mezcla de los valores", formula(cuenta + f" = <b>{vector(O[i])}</b>"),
               fase="Mezclar", seccion=3, para="seccion" if i == n - 1 else "bloque", efecto=tira(i), vars=vs(q=vector(q[i]), f=vector(O[i])),
               paneles=(matriz([o if r <= i else [""] * d for r, o in enumerate(O)], etiquetas_filas=W, etiquetas_cols=["0", "1"], marcas={(i, 0), (i, 1)}, nuevas={(r, c) for r in range(i) for c in range(d)}), entradas), cambia=(True, False),
               resumen={"seccion": ("La salida: un vector nuevo por palabra", "Cada palabra sale con la mezcla de los valores de las palabras a las que miró, según sus porcentajes.")})
    return t
