"""10 · MultiHeadSelfAttention.forward: Q, K, V, cabezas, RoPE, máscara y juntar."""

import sys

from motor import Traza, formula, matriz, num, piezas, vector

sys.path.insert(0, "scripts")
from visual_atencion import export  # noqa: E402


def construir() -> Traza:
    A = export("Once upon a time")  # ya comprueba que sus cuentas = MultiHeadSelfAttention(inputs)
    W = [w.strip() for w in A["palabras"]]
    n, L = len(W), len(W) - 1
    t = Traza(slug="atencion-cabezas", archivo="src/llm/model/attention.py", funcion="MultiHeadSelfAttention.forward",
              ceja="La atención · paso a paso", titulo="La atención completa, con varias cabezas",
              intro_titulo="Pulsa «Siguiente» para pasar «Once upon a time» por la atención",
              intro_texto="Un modelo en miniatura: vectores de 4 números y 2 cabezas de 2. Seguimos todo el camino, de los vectores de entrada a la salida, fijándonos en la palabra «time».",
              efecto_titulo="Las palabras y sus posiciones", leyenda=(("par", "la palabra que seguimos"), ("fus", "ya calculado")),
              paneles=(("Lo que se calcula", "Para las 4 palabras; la fila de «time» resaltada."), ("", "")),
              modo_bloque="Paso", modo_seccion="Etapa", secciones=("Posiciones", "Q, K, V", "RoPE", "Atención", "Salida"),
              descripcion="Vas a ver la pieza donde las palabras se pasan información, de principio a fin.")
    tira = piezas([f"{w} · {i}" for i, w in enumerate(W)], ["par" if i == L else "" for i in range(n)], peq=False)
    fila = lambda m, cols=None: matriz(m, etiquetas_filas=W, etiquetas_cols=cols, marcas={(L, c) for c in range(len(m[0]))})
    vs = lambda **x: [("Palabras", "sequence_length", str(n)), ("Cabezas", "num_heads", "2"), ("Posiciones", "new_positions", x.get("pos", "")), ("«time» ahora", "", x.get("t", ""))]
    t.paso("sequence_length = inputs.shape[-2]", f"Cuenta las palabras: {n}", "La entrada es una tabla con un vector de 4 números por palabra (ya pasada por RMSNorm).",
           fase="Posiciones", seccion=0, efecto=tira, vars=vs(t=vector(A["x"][L])), paneles=(fila(A["x"], ["0", "1", "2", "3"]),))
    t.paso("first_position = cache.length if cache is not None else 0", "Sin caché: empieza en la posición 0", "Al generar con caché, las palabras nuevas irían detrás de las guardadas. Aquí no hay caché.",
           fase="Posiciones", seccion=0, efecto=tira, vars=vs(t=vector(A["x"][L])), paneles=(fila(A["x"], ["0", "1", "2", "3"]),))
    t.paso("new_positions = torch.arange(", f"Posiciones 0 a {n - 1}", "Cada palabra recibe su posición: RoPE las usará para girar.",
           fase="Posiciones", seccion=0, para="seccion", efecto=tira, vars=vs(pos=vector(list(range(n))), t=vector(A["x"][L])), paneles=(fila(A["x"], ["0", "1", "2", "3"]),))
    for nombre, clave, frag, txt in [("Q", "Q", "queries = rearrange(self.q_proj(inputs)", "La consulta: «qué busco». Se multiplica por W_Q y se parte en 2 cabezas de 2 números."),
                                     ("K", "K", "keys = rearrange(self.k_proj(inputs)", "La clave: «cómo me encuentran». Con W_K."),
                                     ("V", "V", "values = rearrange(self.v_proj(inputs)", "El valor: «qué entrego si me eligen». Con W_V.")]:
        t.paso(frag, f"{nombre} = x · W_{nombre}ᵀ, partida en cabezas", txt + f" Para «time»: {nombre} = {vector(A[clave][L])} → cabeza 0 {vector(A[clave][L][:2])} · cabeza 1 {vector(A[clave][L][2:])}.",
               fase="Q, K, V", seccion=1, para="seccion" if nombre == "V" else "bloque", efecto=tira, vars=vs(pos=vector(list(range(n))), t=vector(A[clave][L])),
               paneles=(fila(A[clave], ["c0·0", "c0·1", "c1·0", "c1·1"]),), cambia=(True, False))
    t.paso("queries = self.rope(queries, positions)", f"RoPE gira las consultas: «time» {A['angulos'][L]:.1f}°",
           f"Cada pareja de números se gira un ángulo según la posición (posición 3 → 3 radianes = {A['angulos'][L]:.1f}°). Cabeza 0 de «time»: {vector(A['q'][0][L])} → {vector(A['q_girada'][0][L])}.",
           fase="RoPE", seccion=2, para="bloque", efecto=tira, vars=vs(pos=vector(list(range(n))), t=vector(A["q_girada"][0][L])),
           paneles=(fila([A["q_girada"][0][i] + A["q_girada"][1][i] for i in range(n)], ["c0·0", "c0·1", "c1·0", "c1·1"]),), cambia=(True, False))
    t.paso("keys = self.rope(keys, positions)", "Y las claves, cada una con su posición",
           "Al comparar una consulta girada con una clave girada, lo que cuenta es la diferencia de ángulos: la distancia entre las dos palabras.",
           fase="RoPE", seccion=2, para="seccion", efecto=tira, vars=vs(pos=vector(list(range(n))), t=vector(A["k_girada"][0][L])),
           paneles=(fila([A["k_girada"][0][i] + A["k_girada"][1][i] for i in range(n)], ["c0·0", "c0·1", "c1·0", "c1·1"]),), cambia=(True, False))
    t.paso("mask = key_positions[None, :] <= new_positions[:, None]", "La máscara: cada una mira a sí misma y atrás",
           "Una tabla de sí/no: la palabra de la fila puede mirar a la de la columna solo si no viene después.",
           fase="Atención", seccion=3, efecto=tira, vars=vs(pos=vector(list(range(n)))),
           paneles=(matriz([["sí" if j <= i else "no" for j in range(n)] for i in range(n)], etiquetas_filas=W, etiquetas_cols=W, apagadas={(i, j) for i in range(n) for j in range(n) if j > i}),), cambia=(True, False))
    t.paso("mixed = scaled_dot_product_attention(queries, keys, values, mask)", "Cada cabeza hace su atención",
           f"Puntuar, tapar, repartir y mezclar (lo detalla la página anterior), en las 2 cabezas a la vez. «time», cabeza 0: porcentajes {', '.join(f'{p * 100:.0f} %' for p in A['pesos'][0][L])} → mezcla {vector(A['mezcla'][0][L])}.",
           fase="Atención", seccion=3, para="seccion", efecto=tira, vars=vs(pos=vector(list(range(n))), t=vector(A["mezcla"][0][L] + A["mezcla"][1][L])),
           paneles=(fila([A["mezcla"][0][i] + A["mezcla"][1][i] for i in range(n)], ["c0·0", "c0·1", "c1·0", "c1·1"]),), cambia=(True, False))
    t.paso("return self.output_proj(rearrange(mixed", "Junta las cabezas y las mezcla con W_O",
           f"Las 2 cabezas se ponen una al lado de la otra ({vector(A['juntas'][L])}) y una última capa Linear las mezcla. «time» sale como {vector(A['salida'][L])}: misma forma que entró, con información de las anteriores.",
           fase="Salida", seccion=4, para="seccion", efecto=tira, vars=vs(pos=vector(list(range(n))), t=vector(A["salida"][L])),
           paneles=(fila(A["salida"], ["0", "1", "2", "3"]) + formula("misma forma que la entrada: 4 palabras × 4 números"),), cambia=(True, False))
    return t
