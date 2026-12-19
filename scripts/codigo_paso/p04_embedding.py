"""4 · Embedding: cada número de pieza elige su fila de la tabla."""

import torch
from motor import Traza, matriz, piezas, vector

from llm.generate import load_trained_model
from llm.model.layers import Embedding

TEXTO, COLS = "Once upon a time", 6


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    ids = tok.encode(TEXTO)
    ver = lambda i: tok.vocab[i].decode()
    W = model.token_embeddings.weight.detach()
    t = Traza(slug="embedding", archivo="src/llm/model/layers.py", funcion="Embedding",
              ceja="Los vectores · paso a paso", titulo="Cómo un número se convierte en un vector",
              intro_titulo="Pulsa «Siguiente» para convertir «Once upon a time» en vectores",
              intro_texto=f"Cada pieza tiene un número (su id). La tabla Embedding tiene una fila de 128 números por cada una de las 10.000 piezas: convertir un id en vector es leer su fila. Usamos la tabla ya entrenada.",
              efecto_titulo="Las piezas del texto y su número", leyenda=(("par", "la fila que se lee"), ("fus", "vectores ya leídos")),
              paneles=(("La tabla (un trozo)", f"Filas alrededor del id que se busca; se ven {COLS} de las 128 columnas."), ("Lo que sale", "Un vector por pieza (primeros números).")),
              modo_bloque="Pieza", modo_seccion="Etapa", secciones=("Crear la tabla", "Leer las filas"),
              descripcion="Vas a ver cómo el modelo convierte números de piezas en listas de números con significado.")
    tira = lambda k=None: piezas([f"{ver(i)} · {i}" for i in ids], ["par" if j == k else ("fus" if k is not None and j < k else "") for j in range(len(ids))], peq=False)
    torch.manual_seed(0)
    nueva = Embedding(10000, 128).weight.detach()
    vars0 = [("Filas", "num_embeddings", "10.000"), ("Columnas", "embedding_dim", "128"), ("Id que busca", "token_ids", ""), ("Vector", "self.weight[id]", "")]
    t.paso("class Embedding", "Una tabla de 10.000 × 128", "La pieza Embedding es solo eso: una tabla con una fila por cada pieza del vocabulario y 128 números por fila (1.280.000 números, más de un tercio del modelo).",
           fase="Crear", seccion=0, efecto=tira(), vars=vars0, paneles=(matriz(nueva[425:430, :COLS].tolist(), etiquetas_filas=[str(r) for r in range(425, 430)]), '<div class="vacio">Aún no se ha leído nada.</div>'))
    t.paso("self.weight = truncated_normal_parameter(", "Al crearla, números al azar",
           "Se rellena con números al azar de una campana de Gauss (desviación 1), recortados a ±3 para que ninguno empiece enorme. Así estaba la tabla antes de entrenar.",
           fase="Crear", seccion=0, para="seccion", efecto=tira(), vars=vars0, paneles=(matriz(nueva[425:430, :COLS].tolist(), etiquetas_filas=[str(r) for r in range(425, 430)]), '<div class="vacio">Aún no se ha leído nada.</div>'),
           resumen={"seccion": ("La tabla: 10.000 filas de 128 números", "Empieza al azar y el entrenamiento la ajusta para que piezas que se usan parecido tengan filas parecidas.")})
    salida = []
    for k, i in enumerate(ids):
        fila = W[i, :COLS].tolist()
        salida.append(fila)
        filas = list(range(max(0, i - 2), i + 3))
        t.paso("return self.weight[token_ids]", f"«{ver(i)}» es el {i}: lee la fila {i}",
               f"Indexar la tabla con {i} copia su fila: los 128 números que el entrenamiento le dio a «{ver(i)}». No hay ninguna cuenta: solo leer.",
               fase="Leer", seccion=1, para="bloque", efecto=tira(k),
               vars=[("Filas", "num_embeddings", "10.000"), ("Columnas", "embedding_dim", "128"), ("Id que busca", "token_ids", str(i)), ("Vector", "self.weight[id]", vector(fila[:3], d=2) + " …")],
               paneles=(matriz(W[filas[0]:filas[-1] + 1, :COLS].tolist(), etiquetas_filas=[str(r) for r in filas], marcas={(filas.index(i), c) for c in range(COLS)}),
                        "".join(f'<div style="margin:4px 0">{piezas([ver(ids[j])])} {vector(s, d=2, nuevas=range(COLS) if j < k else (), marcas=range(COLS) if j == k else ())}</div>' for j, s in enumerate(salida))), cambia=(True, True))
    real = model.token_embeddings(torch.tensor([ids]))[0]
    assert torch.equal(real, W[ids]), "no coincide con Embedding.forward"
    t.paso("return self.weight[token_ids]", f"Sale una tabla de {len(ids)} × 128", f"Para las {len(ids)} piezas a la vez: entra (1, {len(ids)}) números y sale (1, {len(ids)}, 128). Es lo que reciben los bloques del modelo.",
           fase="Leer", seccion=1, para="seccion", efecto=tira(len(ids)),
           vars=[("Filas", "num_embeddings", "10.000"), ("Columnas", "embedding_dim", "128"), ("Id que busca", "token_ids", str(ids)), ("Vector", "self.weight[id]", f"({len(ids)}, 128)")],
           paneles=('<div class="nota">Cada fila de la salida es una copia exacta de la fila de su id.</div>', "".join(f'<div style="margin:4px 0">{piezas([ver(ids[j])])} {vector(s, d=2, nuevas=range(COLS))}</div>' for j, s in enumerate(salida))))
    return t
