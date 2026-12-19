"""6 · RMSNorm.forward: dividir el vector por su tamaño típico."""

import math

import torch
from motor import Traza, formula, num, vector

from llm.model.layers import RMSNorm

X = [-0.4711, -1.0470, 0.4255, -1.5516]  # el vector de «time» en el modelo en miniatura (capítulo 6 del libro)


def construir() -> Traza:
    capa = RMSNorm(4)
    x = torch.tensor(X)
    t = Traza(slug="rmsnorm", archivo="src/llm/model/layers.py", funcion="RMSNorm.forward",
              ceja="Las piezas básicas · paso a paso", titulo="Cómo RMSNorm devuelve el vector a tamaño 1",
              intro_titulo="Pulsa «Siguiente» para normalizar un vector de 4 números",
              intro_texto="Después de sumar muchas correcciones, los vectores crecen. RMSNorm divide cada número por la raíz de la media de los cuadrados, para que el vector tenga un tamaño típico de 1 antes de cada pieza.",
              efecto_titulo="El vector que entra", leyenda=(("par", "lo que se calcula ahora"), ("fus", "ya normalizado")),
              paneles=(("Las cuentas", "Cuadrados, media, raíz y división, con los números reales."), ("", "")),
              modo_bloque="Cuenta", modo_seccion="Etapa", secciones=("Preparar", "Medir", "Dividir"),
              descripcion="Vas a ver la cuenta que mantiene estables los números dentro del modelo.")
    cuadrados = [v * v for v in X]
    media = sum(cuadrados) / 4
    rms = math.sqrt(media + capa.eps)
    n = [v / rms for v in X]
    v = lambda **k: [("Entrada", "inputs", vector(X)), ("Tamaño típico", "root_mean_square", k.get("rms", "")), ("Normalizado", "normalized", k.get("n", "")), ("Pesos g", "self.weight", vector([1.0] * 4, d=1))]
    t.paso("input_dtype = inputs.dtype", "Apunta el tipo de número de la entrada", "Guarda si la entrada venía en 32 o en 16 bits, para devolver el resultado en el mismo tipo.",
           fase="Preparar", seccion=0, efecto=vector(X), vars=v(), paneles=('<div class="vacio">Aún no hay cuentas.</div>',))
    t.paso("inputs_in_float32 = inputs.to(torch.float32)", "Calcula en 32 bits", "Aunque la entrada venga en 16 bits (en la GPU), estas cuentas se hacen en 32: elevar al cuadrado y sumar pierde precisión con pocos bits.",
           fase="Preparar", seccion=0, para="seccion", efecto=vector(X), vars=v(), paneles=('<div class="vacio">Aún no hay cuentas.</div>',))
    t.paso(("root_mean_square = torch.sqrt(", 0), "Eleva al cuadrado cada número", " · ".join(f"({num(a, 4)})² = {num(b, 4)}" for a, b in zip(X, cuadrados)),
           fase="Medir", seccion=1, efecto=vector(X, marcas=range(4)), vars=v(), paneles=(formula("cuadrados = " + vector(cuadrados, d=4)),), cambia=(True, False))
    t.paso(("root_mean_square = torch.sqrt(", 0), f"La media: {media:.4f}", f"Suma los 4 cuadrados y divide entre 4: ({' + '.join(num(c, 4) for c in cuadrados)}) / 4 = {num(media, 4)}.",
           fase="Medir", seccion=1, efecto=vector(X), vars=v(), paneles=(formula("cuadrados = " + vector(cuadrados, d=4)) + formula(f"media = <b>{num(media, 4)}</b>"),), cambia=(True, False))
    t.paso(("root_mean_square = torch.sqrt(", 0), f"La raíz: {rms:.4f}", f"√({num(media, 4)} + {capa.eps}) = {num(rms, 4)}. El ε es diminuto: solo evita dividir por cero si el vector fuera todo ceros.",
           fase="Medir", seccion=1, para="seccion", efecto=vector(X), vars=v(rms=num(rms, 4)), paneles=(formula("cuadrados = " + vector(cuadrados, d=4)) + formula(f"media = {num(media, 4)}") + formula(f"rms = √(media + ε) = <b>{num(rms, 4)}</b>"),), cambia=(True, False))
    t.paso("normalized = inputs_in_float32 / root_mean_square", "Divide cada número por la raíz", " · ".join(f"{num(a, 4)} / {num(rms, 4)} = {num(b, 4)}" for a, b in zip(X, n)),
           fase="Dividir", seccion=2, efecto=vector(n, nuevas=range(4)), vars=v(rms=num(rms, 4), n=vector(n)), paneles=(formula(f"rms = {num(rms, 4)}") + formula("normalizado = " + vector(n, nuevas=range(4))),), cambia=(True, False))
    real = capa(x).detach().tolist()
    assert all(abs(a - b) < 1e-6 for a, b in zip(real, n)), "no coincide con RMSNorm.forward"
    nuevo_rms = math.sqrt(sum(a * a for a in n) / 4)
    t.paso("return (normalized * self.weight).to(input_dtype)", "Multiplica por los pesos g y devuelve", f"Los pesos g empiezan en 1 (no cambian nada) y el entrenamiento los ajusta. Comprobación: el tamaño típico del resultado es √(media de sus cuadrados) = {nuevo_rms:.4f}.",
           fase="Dividir", seccion=2, para="seccion", efecto=vector(n, nuevas=range(4)), vars=v(rms=num(rms, 4), n=vector(n)), paneles=(formula("salida = normalizado · g = " + vector(n, nuevas=range(4))) + formula(f"tamaño típico de la salida = <b>{nuevo_rms:.4f}</b>"),))
    return t
