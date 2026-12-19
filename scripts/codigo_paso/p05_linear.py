"""5 · Linear: cada número de la salida es una suma de productos."""

import math

import torch
from motor import Traza, factor, formula, matriz, num, vector

from llm.model.layers import Linear

ENTRA, SALE = 4, 3


def construir() -> Traza:
    torch.manual_seed(0)
    capa = Linear(ENTRA, SALE)
    W = capa.weight.detach()
    x = torch.tensor([0.5, -1.2, 0.8, 0.3])
    t = Traza(slug="linear", archivo="src/llm/model/layers.py", funcion="Linear",
              ceja="Las piezas básicas · paso a paso", titulo="Cómo una capa Linear mezcla los números",
              intro_titulo="Pulsa «Siguiente» para multiplicar un vector de 4 números por una matriz",
              intro_texto="Una capa Linear tiene una tabla de pesos W. Cada número de la salida se calcula multiplicando la entrada por una fila de W, número a número, y sumando. Lo vemos en miniatura: 4 números entran, 3 salen.",
              efecto_titulo="La entrada x", leyenda=(("par", "lo que se multiplica ahora"), ("fus", "ya calculado")),
              paneles=(("Los pesos W", f"{SALE} filas (una por número de salida) × {ENTRA} columnas."), ("La salida y = x · Wᵀ", "Se va llenando número a número.")),
              modo_bloque="Número de salida", modo_seccion="Etapa", secciones=("Crear los pesos", "Multiplicar"),
              descripcion="Vas a ver la cuenta que más se repite dentro de un modelo de lenguaje.")
    y = [None] * SALE
    std = math.sqrt(2.0 / (ENTRA + SALE))
    base = lambda **k: [("Entrada", "inputs", vector(x.tolist(), d=2, marcas=k.get("mx", ()))), ("Fila de W", "weight[j]", k.get("fila", "")), ("Suma", "y[j]", k.get("suma", ""))]
    t.paso("standard_deviation = math.sqrt(2.0 / (in_features + out_features))", f"Elige cuánto varían los pesos: {std:.3f}",
           f"√(2 / ({ENTRA} + {SALE})) = {std:.4f}. Con esta desviación, los números no se apagan ni se disparan al pasar por muchas capas.",
           fase="Crear", seccion=0, efecto=vector(x.tolist(), d=2), vars=base(), paneles=('<div class="vacio">Todavía no hay pesos.</div>', '<div class="vacio">—</div>'))
    t.paso("self.weight = truncated_normal_parameter((out_features, in_features)", f"Crea los pesos al azar: {SALE} × {ENTRA}",
           "Una tabla de números al azar con esa desviación. El entrenamiento los ajustará; nadie decide a mano qué vale cada uno.",
           fase="Crear", seccion=0, para="seccion", efecto=vector(x.tolist(), d=2), vars=base(), paneles=(matriz(W.tolist()), vector([None] * SALE)), cambia=(True, False))
    for j in range(SALE):
        acumulado = 0.0
        terminos = []
        for i in range(ENTRA):
            acumulado += float(x[i] * W[j, i])
            terminos.append(f"{factor(float(x[i]), 2)}·{factor(float(W[j, i]))}")
            fin = i == ENTRA - 1
            if fin:
                y[j] = acumulado
            t.paso("return inputs @ self.weight.T", f"y[{j}]: suma el producto {i + 1} de {ENTRA}" if not fin else f"y[{j}] = {acumulado:.4f}",
                   f"Multiplica el número {i} de la entrada ({num(float(x[i]), 2)}) por el peso W[{j}][{i}] ({num(float(W[j, i]))}) y lo suma: ahora la suma vale {num(acumulado, 4)}." + (" Era el último: ese es el número de salida." if fin else ""),
                   fase="Multiplicar", seccion=1, para="bloque" if fin else "linea", efecto=vector(x.tolist(), d=2, marcas={i}),
                   vars=base(mx={i}, fila=vector(W[j].tolist(), marcas={i}), suma=num(acumulado, 4)),
                   paneles=(matriz(W.tolist(), marcas={(j, i)}, nuevas={(r, c) for r in range(j) for c in range(ENTRA)}), vector(y, d=4, nuevas=range(j), marcas={j} if fin else ()) + formula(f"y[{j}] = " + " + ".join(terminos) + f" = <b>{num(acumulado, 4)}</b>")),
                   cambia=(True, fin), resumen={"bloque": (f"y[{j}] = {acumulado:.4f}", f"La entrada multiplicada por la fila {j} de W, número a número, y sumado: " + " + ".join(terminos) + ".")})
    real = capa(x).detach()
    assert torch.allclose(real, torch.tensor(y), atol=1e-6), "no coincide con Linear.forward"
    t.paso("return inputs @ self.weight.T", f"Sale un vector de {SALE} números", f"«@» hace todas estas sumas de una vez (y para lotes enteros). Entran {ENTRA} números, salen {SALE}: {', '.join(num(v, 4) for v in y)}. Una capa Linear no tiene sesgo (ningún número que se sume al final).",
           fase="Multiplicar", seccion=1, para="seccion", efecto=vector(x.tolist(), d=2), vars=base(suma=vector(y, d=4)), paneles=(matriz(W.tolist()), vector(y, d=4, nuevas=range(SALE))), cambia=(False, True))
    return t
