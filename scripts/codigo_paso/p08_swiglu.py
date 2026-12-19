"""8 · SwiGLU: agrandar, activar con SiLU, multiplicar por la compuerta y volver."""

import math

import torch
from motor import Traza, formula, matriz, num, vector

from llm.model.layers import SwiGLU, silu

D, DFF = 4, 6
X = [-0.2521, -1.1239, 0.1682, -1.6263]  # el vector de «time» tras la 2.ª RMSNorm (modelo en miniatura)


def construir() -> Traza:
    torch.manual_seed(0)
    capa = SwiGLU(D, DFF)
    x = torch.tensor(X)
    with torch.no_grad():
        a = capa.w1(x).tolist()
        s = silu(capa.w1(x)).tolist()
        g = capa.w3(x).tolist()
        prod = [u * v for u, v in zip(s, g)]
        y = capa.w2(torch.tensor(prod)).tolist()
        real = capa(x).tolist()
    assert all(abs(p - q) < 1e-6 for p, q in zip(real, y)), "no coincide con SwiGLU.forward"
    t = Traza(slug="swiglu", archivo="src/llm/model/layers.py", funcion="SwiGLU",
              ceja="Las piezas básicas · paso a paso", titulo="Cómo SwiGLU procesa el vector de cada palabra",
              intro_titulo="Pulsa «Siguiente» para pasar un vector de 4 números por el taller SwiGLU",
              intro_texto=f"SwiGLU agranda el vector a {DFF} números por dos caminos, en uno deja pasar los positivos y apaga los negativos (SiLU), los multiplica entre sí (el otro camino hace de compuerta) y lo devuelve a {D} números.",
              efecto_titulo="El vector que entra", leyenda=(("par", "lo que se calcula ahora"), ("fus", "ya calculado")),
              paneles=(("Los cálculos", "Cada etapa, con los números reales."), ("", "")),
              modo_bloque="Etapa", modo_seccion="Parte", secciones=("Crear las capas", "Calcular"),
              descripcion="Vas a ver el taller que procesa cada palabra después de la atención.")
    vs = lambda **k: [("Entrada", "inputs", vector(X)), ("Activada", "activated", k.get("a", "")), ("Compuerta", "gate", k.get("g", "")), ("Salida", "w2(…)", k.get("y", ""))]
    hist = []
    for frag, tit, tx in [("self.w1 = Linear(d_model, d_ff)", f"w1: una capa Linear de {D} a {DFF}", "La rama que se activará con SiLU. Sus pesos empiezan al azar."),
                          ("self.w3 = Linear(d_model, d_ff)", f"w3: otra Linear de {D} a {DFF}", "La rama «compuerta»: multiplicará a la otra, número a número."),
                          ("self.w2 = Linear(d_ff, d_model)", f"w2: una Linear de {DFF} a {D}", "Devuelve el resultado al tamaño original.")]:
        t.paso(frag, tit, tx, fase="Crear", seccion=0, para="seccion" if "w2" in frag else "linea", efecto=vector(X), vars=vs(), paneles=('<div class="vacio">Aún no hay cálculos.</div>',),
               resumen={"seccion": ("Tres capas Linear", f"w1 y w3 agrandan de {D} a {DFF}; w2 devuelve a {D}. Nadie decide qué hace cada una: lo aprenden al entrenar.")})
    hist.append(formula("w1 · x = " + vector(a, nuevas=range(DFF))))
    t.paso("activated = silu(self.w1(inputs))", f"Agranda con w1: {DFF} números", f"Multiplica la entrada por w1 (como en Linear): salen {DFF} números.",
           fase="Calcular", seccion=1, efecto=vector(X), vars=vs(), paneles=("".join(hist),), cambia=(True, False))
    hist.append(formula("SiLU(z) = z / (1 + e<sup>−z</sup>) → " + vector(s, nuevas=range(DFF))))
    ej = max(range(DFF), key=lambda i: abs(a[i]))
    t.paso("activated = silu(self.w1(inputs))", "Aplica SiLU a cada uno", f"SiLU deja pasar casi igual los positivos y apaga suavemente los negativos. Por ejemplo: SiLU({num(a[ej])}) = {num(a[ej])} / (1 + e<sup>{num(-a[ej])}</sup>) = {num(s[ej])}.",
           fase="Calcular", seccion=1, para="bloque", efecto=vector(X), vars=vs(a=vector(s, d=2)), paneles=("".join(hist),), cambia=(True, False))
    hist.append(formula("compuerta = w3 · x = " + vector(g, nuevas=range(DFF))))
    t.paso("gate = self.w3(inputs)", "La compuerta: w3 · x", f"Por el otro camino, la entrada se multiplica por w3: otros {DFF} números.",
           fase="Calcular", seccion=1, para="bloque", efecto=vector(X), vars=vs(a=vector(s, d=2), g=vector(g, d=2)), paneles=("".join(hist),), cambia=(True, False))
    hist.append(formula("activada ⊙ compuerta = " + vector(prod, nuevas=range(DFF))))
    hist.append(formula("salida = w2 · (…) = " + vector(y, marcas=range(D))))
    t.paso("return self.w2(activated * gate)", f"Multiplica y vuelve a {D} números", f"Multiplica la rama activada por la compuerta número a número (⊙): donde la compuerta es casi 0, apaga; donde es grande, refuerza. Luego w2 lo devuelve a {D} números: {', '.join(num(v) for v in y)}.",
           fase="Calcular", seccion=1, para="seccion", efecto=vector(X), vars=vs(a=vector(s, d=2), g=vector(g, d=2), y=vector(y, d=2)), paneles=("".join(hist),), cambia=(True, False))
    return t
