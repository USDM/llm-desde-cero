"""11 · TransformerBlock.forward: atención y SwiGLU, cada una sumando su corrección."""

import sys

from motor import Traza, factor, formula, matriz, num, piezas, vector

sys.path.insert(0, "scripts")
from fabrica_modelo import EXAMPLE_TEXT, MINI_CONFIG, compute  # noqa: E402


def construir() -> Traza:
    M = compute(EXAMPLE_TEXT, MINI_CONFIG)  # compute() ya comprueba que estas cuentas = block(hidden)
    B = M["bloques"][0]
    W = [w.strip() for w in M["palabras"]]
    L = len(W) - 1
    t = Traza(slug="bloque", archivo="src/llm/model/transformer.py", funcion="TransformerBlock.forward",
              ceja="El Transformer · paso a paso", titulo="Un bloque: mirar, procesar y sumar",
              intro_titulo="Pulsa «Siguiente» para pasar «Once upon a time» por un bloque",
              intro_texto="Un bloque tiene dos mitades: la atención (mirar a las anteriores) y SwiGLU (procesar). Ninguna reemplaza el vector: cada una le SUMA una corrección. Modelo en miniatura, vectores de 4 números; seguimos «time».",
              efecto_titulo="Las palabras", leyenda=(("par", "la palabra que seguimos"), ("fus", "ya sumado")),
              paneles=(("El vector de «time», paso a paso", "Cada línea: lo que sale de cada pieza."), ("", "")),
              modo_bloque="Pieza", modo_seccion="Mitad", secciones=("Mitad 1: atención", "Mitad 2: SwiGLU"),
              descripcion="Vas a ver por qué el modelo puede apilar muchos bloques sin perder lo que ya sabía.")
    tira = piezas(W, ["par" if i == L else "" for i in range(len(W))], peq=False)
    filas = []
    def panel(*nuevas):
        return "".join(f'<div class="fila-p {"ahora" if k == len(filas) - 1 else "hecha"}"><span class="marca">{"▸" if k == len(filas) - 1 else "✓"}</span><span><b style="font-size:12px">{e}</b><br>{v}</span><span class="n"></span></div>' for k, (e, v) in enumerate(filas))
    vs = lambda **x: [("Entra", "inputs", vector(B["entra"][L])), ("Tras la atención", "after_attention", x.get("a", "")), ("Sale", "return", x.get("s", ""))]
    pasos = [
        ("after_attention = inputs + self.attention(self.attention_norm(inputs)", "RMSNorm: una copia de tamaño 1", "norm1", "Se normaliza una COPIA del vector (el original no se toca) para que la atención reciba números estables.", 0, "linea", {}),
        ("after_attention = inputs + self.attention(self.attention_norm(inputs)", "La atención propone una corrección", "atencion", "La atención mira a las palabras anteriores y devuelve una corrección (otro vector de 4 números).", 0, "linea", {}),
        ("after_attention = inputs + self.attention(self.attention_norm(inputs)", "Suma la corrección al vector", "tras_atencion", None, 0, "seccion", {"a": True}),
        ("return after_attention + self.feed_forward(self.feed_forward_norm(after_attention))", "RMSNorm otra vez", "norm2", "Otra copia normalizada, ahora de lo que salió de la primera mitad.", 1, "linea", {"a": True}),
        ("return after_attention + self.feed_forward(self.feed_forward_norm(after_attention))", "SwiGLU propone otra corrección", "swiglu", "El taller procesa lo que la palabra sabe ahora y devuelve otra corrección.", 1, "linea", {"a": True}),
        ("return after_attention + self.feed_forward(self.feed_forward_norm(after_attention))", "Suma y sale del bloque", "sale", None, 1, "seccion", {"a": True, "s": True}),
    ]
    for frag, titulo, clave, texto, sec, para, k in pasos:
        v = B[clave][L]
        if clave == "tras_atencion":
            texto = "Atajo residual: entra + corrección, número a número. " + formula(" · ".join(f"{num(a)} + {factor(c)} = <b>{num(s)}</b>" for a, c, s in zip(B["entra"][L], B["atencion"][L], v)))
        if clave == "sale":
            texto = "Otra vez el atajo: lo que había + la corrección de SwiGLU. " + formula(" · ".join(f"{num(a)} + {factor(c)} = <b>{num(s)}</b>" for a, c, s in zip(B["tras_atencion"][L], B["swiglu"][L], v))) + "Misma forma que entró: por eso se pueden apilar bloques."
        filas.append((titulo, vector(v, nuevas=range(4) if clave in ("tras_atencion", "sale") else (), marcas=range(4) if clave not in ("tras_atencion", "sale") else ())))
        t.paso(frag, titulo, texto, fase="", seccion=sec, para=para, efecto=tira,
               vars=vs(a=vector(B["tras_atencion"][L]) if k.get("a") else "", s=vector(B["sale"][L]) if k.get("s") else ""),
               paneles=(panel(),), cambia=(True, False))
    return t
