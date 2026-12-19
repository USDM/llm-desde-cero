"""14 · AdamW.step: mover cada peso con la media de sus gradientes."""

import math

import torch
from motor import Traza, factor, formula, num, vector

from llm.training.optimizer import AdamW

LR, WD = 0.001, 0.1
GRADS = [[0.30, -0.80, 0.05], [-0.20, 0.10, 0.60]]  # los gradientes de dos pasos seguidos (inventados, pequeños, para ver las cuentas)


def construir() -> Traza:
    w0 = [0.50, -0.25, 0.10]
    p = torch.nn.Parameter(torch.tensor(w0))
    opt = AdamW([p], learning_rate=LR, betas=(0.9, 0.95), weight_decay=WD)
    t = Traza(slug="adamw", archivo="src/llm/training/optimizer.py", funcion="AdamW.step",
              ceja="Aprender · paso a paso", titulo="Cómo AdamW corrige los pesos",
              intro_titulo="Pulsa «Siguiente» para dar dos pasos de AdamW a 3 pesos",
              intro_texto="Tres pesos y sus gradientes en dos pasos seguidos. AdamW recuerda, para cada peso, la media de sus gradientes (m, «hacia dónde») y la de sus cuadrados (v, «cuánto se mueve»), y mueve el peso un paso de tamaño learning rate × m / √v.",
              efecto_titulo="Los pesos", leyenda=(("par", "lo que cambia ahora"), ("fus", "ya actualizado")),
              paneles=(("Las memorias de AdamW", "m y v de cada peso, después de este paso."), ("Las cuentas", "Con los números de este momento.")),
              modo_bloque="Cuenta", modo_seccion="Paso", secciones=("Paso 1", "Paso 2"),
              descripcion="Vas a ver la regla que, repetida cientos de veces, hace que el modelo aprenda.")
    m, v, w = [0.0] * 3, [0.0] * 3, list(w0)
    for paso, g in enumerate(GRADS):
        p.grad = torch.tensor(g)
        n = paso + 1
        b1c, b2c = 1 - 0.9 ** n, 1 - 0.95 ** n
        step = LR / b1c
        vs = lambda **x: [("Pesos", "parameter", vector(w, d=5)), ("Gradientes", "gradient", vector(g, d=2)), ("Paso n.º", "step_count", str(n)), ("Tamaño del paso", "step_size", x.get("s", ""))]
        mem = lambda: formula("m = " + vector(m, d=5)) + formula("v = " + vector(v, d=6))
        t.paso("self.step_count += 1", f"Paso número {n}", "Cuenta los pasos: hace falta para corregir que m y v empiezan en 0.", seccion=paso, efecto=vector(w, d=5), vars=vs(), paneles=(mem(), formula(f"gradientes de este paso = {vector(g, d=2)}")))
        t.paso("bias_correction1 = 1 - beta1 ** self.step_count", f"Corrección del arranque: {b1c:.4f} y {b2c:.4f}",
               f"1 − 0,9<sup>{n}</sup> = {b1c:.4f} · 1 − 0,95<sup>{n}</sup> = {b2c:.4f}. Al principio m y v son pequeñas (empezaron en 0); dividir por esto lo compensa. Tras muchos pasos, valen casi 1.",
               seccion=paso, efecto=vector(w, d=5), vars=vs(), paneles=(mem(), formula(f"corr₁ = {b1c:.4f} · corr₂ = {b2c:.4f}")))
        t.paso("step_size = self.learning_rate / bias_correction1", f"Tamaño del paso: {step:.5f}", f"learning rate / corr₁ = {LR} / {b1c:.4f} = {step:.5f}.",
               seccion=paso, para="bloque", efecto=vector(w, d=5), vars=vs(s=num(step, 5)), paneles=(mem(), formula(f"step_size = {LR} / {b1c:.4f} = <b>{step:.5f}</b>")))
        for i in range(3):
            antes = w[i]
            w[i] = w[i] * (1 - LR * WD)
            t.paso("parameter.mul_(1 - self.learning_rate * self.weight_decay)", f"Peso {i}: lo encoge un poquito", f"{factor(antes, 5)} × (1 − {LR}·{WD}) = {num(w[i], 6)}. Encoger todos los pesos un poco evita que crezcan sin necesidad (weight decay).",
                   seccion=paso, efecto=vector(w, d=5, marcas={i}), vars=vs(s=num(step, 5)), paneles=(mem(), formula(f"w[{i}] = {factor(antes, 5)} · (1 − {LR * WD}) = <b>{num(w[i], 6)}</b>")), cambia=(False, True))
            m_ant, v_ant = m[i], v[i]
            m[i] = 0.9 * m[i] + 0.1 * g[i]
            t.paso("first.mul_(beta1).add_(gradient, alpha=1 - beta1)", f"Peso {i}: actualiza m (hacia dónde)", f"m = 0,9 · {factor(m_ant, 5)} + 0,1 · {factor(g[i], 2)} = {num(m[i], 5)}: la dirección, suavizada con la historia.",
                   seccion=paso, efecto=vector(w, d=5, marcas={i}), vars=vs(s=num(step, 5)), paneles=(mem(), formula(f"m[{i}] = 0.9·{factor(m_ant, 5)} + 0.1·{factor(g[i], 2)} = <b>{num(m[i], 5)}</b>")), cambia=(True, True))
            v[i] = 0.95 * v[i] + 0.05 * g[i] ** 2
            t.paso("second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)", f"Peso {i}: actualiza v (cuánto se mueve)", f"v = 0,95 · {num(v_ant, 6)} + 0,05 · {factor(g[i], 2)}² = {num(v[i], 6)}: el tamaño típico de sus gradientes.",
                   seccion=paso, efecto=vector(w, d=5, marcas={i}), vars=vs(s=num(step, 5)), paneles=(mem(), formula(f"v[{i}] = 0.95·{num(v_ant, 6)} + 0.05·{factor(g[i], 2)}² = <b>{num(v[i], 6)}</b>")), cambia=(True, True))
            den = math.sqrt(v[i]) / math.sqrt(b2c) + 1e-8
            t.paso("denominator = (second.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)", f"Peso {i}: √v corregida = {den:.5f}", f"√{num(v[i], 6)} / √{b2c:.4f} + ε = {den:.5f}.",
                   seccion=paso, efecto=vector(w, d=5, marcas={i}), vars=vs(s=num(step, 5)), paneles=(mem(), formula(f"denominador = <b>{den:.5f}</b>")), cambia=(False, True))
            antes = w[i]
            w[i] = w[i] - step * m[i] / den
            t.paso("parameter.addcdiv_(first, denominator, value=-step_size)", f"Peso {i}: {antes:.5f} → {w[i]:.5f}",
                   f"w −= step_size · m / denominador = {num(antes, 6)} − {num(step, 5)} · {factor(m[i], 5)} / {num(den, 5)} = <b>{num(w[i], 6)}</b>. " + ("Gradiente positivo: el peso baja." if g[i] > 0 else "Gradiente negativo: el peso sube."),
                   seccion=paso, para="seccion" if i == 2 else "bloque", efecto=vector(w, d=5, nuevas=range(i), marcas={i}), vars=vs(s=num(step, 5)),
                   paneles=(mem(), formula(f"w[{i}] = {num(antes, 6)} − {num(step, 5)}·{factor(m[i], 5)}/{num(den, 5)} = <b>{num(w[i], 6)}</b>")), cambia=(False, True),
                   resumen={"bloque": (f"Peso {i}: {antes:.5f} → {w[i]:.5f}", f"Encoger, actualizar m y v, y moverlo step_size · m / √v."),
                            "seccion": (f"Paso {n}: pesos nuevos", f"Los 3 pesos pasan a {vector(w, d=5)}. Fíjate en que el tamaño del movimiento es parecido aunque los gradientes sean muy distintos: AdamW mira la dirección, no tanto el tamaño.")})
        opt.step()
        assert all(abs(a - b) < 1e-6 for a, b in zip(p.detach().tolist(), w)), "no coincide con AdamW.step"
    return t
