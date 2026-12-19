"""12 · TransformerLM.forward: números → Embedding → bloques → norma final → puntuaciones."""

import sys

from motor import Traza, formula, matriz, num, piezas, vector

sys.path.insert(0, "scripts")
from fabrica_modelo import EXAMPLE_TEXT, MINI_CONFIG, compute  # noqa: E402


def construir() -> Traza:
    M = compute(EXAMPLE_TEXT, MINI_CONFIG)  # compute() ya comprueba que estas cuentas = model(ids)
    W = [w.strip() for w in M["palabras"]]
    n, L = len(W), len(W) - 1
    cols = ["0", "1", "2", "3"]
    t = Traza(slug="modelo", archivo="src/llm/model/transformer.py", funcion="TransformerLM.forward",
              ceja="El Transformer · paso a paso", titulo="El modelo completo: de números a puntuaciones",
              intro_titulo="Pulsa «Siguiente» para pasar «Once upon a time» por todo el modelo",
              intro_texto=f"Modelo en miniatura y sin entrenar: vectores de {MINI_CONFIG.d_model} números, {MINI_CONFIG.num_layers} bloques, 10.000 palabras posibles. Al final, cada posición tiene una puntuación para cada palabra.",
              efecto_titulo="Lo que entra: los números de las piezas", leyenda=(("par", "la palabra que seguimos"), ("fus", "ya calculado")),
              paneles=(("La tabla de vectores", "Una fila por palabra; cambia al pasar por cada pieza."), ("La predicción de «time»", "Las favoritas como palabra siguiente.")),
              modo_bloque="Pieza", modo_seccion="Etapa", secciones=("Comprobar", "Embedding", "Bloques", "Salida"),
              descripcion="Vas a ver el recorrido entero del modelo, de los números de las piezas a sus apuestas.")
    tira = piezas([f"{w} · {i}" for w, i in zip(W, M["ids"])], ["par" if i == L else "" for i in range(n)], peq=False)
    tabla = lambda m: matriz(m, etiquetas_filas=W, etiquetas_cols=cols, marcas={(L, c) for c in range(4)})
    pred = "".join(f'<div style="margin:3px 0">{piezas([w.strip() or w])} {p * 100:.4f} %</div>' for w, p, _ in M["predicciones"][L]["top"])
    vs = lambda **x: [("Palabras", "sequence_length", str(n)), ("En la caché", "already_cached", "0"), ("Forma", "hidden", x.get("f", ""))]
    t.paso("sequence_length = token_ids.shape[-1]", f"{n} palabras", "Cuenta cuántas piezas llegan.", seccion=0, efecto=tira, vars=vs(), paneles=('<div class="vacio">Aún no hay vectores.</div>', '<div class="vacio">—</div>'))
    t.paso("already_cached = cache.length if cache is not None else 0", "Sin caché: 0 guardadas", "Al generar con caché, aquí se contarían las piezas ya leídas.", seccion=0, efecto=tira, vars=vs(), paneles=('<div class="vacio">Aún no hay vectores.</div>', '<div class="vacio">—</div>'))
    t.paso("if already_cached + sequence_length > self.context_length:", f"¿Caben? {n} ≤ {MINI_CONFIG.context_length}: sí", f"El modelo solo puede leer {MINI_CONFIG.context_length} piezas de una vez; si no cupieran, daría un error claro.",
           seccion=0, para="seccion", efecto=tira, vars=vs(), paneles=('<div class="vacio">Aún no hay vectores.</div>', '<div class="vacio">—</div>'))
    t.paso("hidden = self.token_embeddings(token_ids)", "Embedding: un vector por número", "Cada número elige su fila de la tabla (página de Embedding).",
           seccion=1, para="seccion", efecto=tira, vars=vs(f=f"(1, {n}, {MINI_CONFIG.d_model})"), paneles=(tabla(M["embedding"]), '<div class="vacio">—</div>'), cambia=(True, False))
    t.paso("layer_caches = cache.layers if cache is not None else [None] * len(self.layers)", "Sin caché para ningún bloque", f"Una lista de {MINI_CONFIG.num_layers} «nada», una por bloque.",
           seccion=2, efecto=tira, vars=vs(f=f"(1, {n}, {MINI_CONFIG.d_model})"), paneles=(tabla(M["embedding"]), '<div class="vacio">—</div>'))
    for b, blo in enumerate(M["bloques"]):
        t.paso("hidden = block(hidden, cache=layer_cache)", f"Bloque {b + 1}: atención + SwiGLU, sumando",
               f"Cada vector sale del bloque {b + 1} con dos correcciones sumadas (página del bloque). «time»: {vector(blo['entra'][L])} → {vector(blo['sale'][L])}. Misma forma.",
               seccion=2, para="seccion" if b == len(M["bloques"]) - 1 else "bloque", efecto=tira, vars=vs(f=f"(1, {n}, {MINI_CONFIG.d_model})"), paneles=(tabla(blo["sale"]), '<div class="vacio">—</div>'), cambia=(True, False))
    t.paso("return self.output_layer(self.final_norm(hidden))", "Norma final y capa de salida",
           f"Una última RMSNorm y una capa Linear de {MINI_CONFIG.d_model} a 10.000: cada posición recibe una puntuación para cada palabra. Sin entrenar, todas rondan el 0,01 % (1 entre 10.000).",
           seccion=3, para="seccion", efecto=tira, vars=vs(f=f"(1, {n}, 10000)"),
           paneles=(matriz(M["logits_primeros"], etiquetas_filas=W, etiquetas_cols=["pal. 0", "1", "2", "3", "4", "5"], marcas={(L, c) for c in range(6)}) + formula("… y 9.994 columnas más"), pred), cambia=(True, True))
    return t
