"""7 · softmax: de puntuaciones a porcentajes que suman 100 %."""

import math

import torch
from motor import Traza, barras, formula, num, piezas, vector

from llm.generate import load_trained_model
from llm.model.layers import softmax

TEXTO, N = "Once upon a time", 6


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    with torch.no_grad():
        todas = model(torch.tensor([tok.encode(TEXTO)]))[0, -1]
    top = todas.topk(N)
    s = top.values.tolist()
    palabras = [tok.vocab[int(i)].decode().replace(" ", "␣") for i in top.indices]
    t = Traza(slug="softmax", archivo="src/llm/model/layers.py", funcion="softmax",
              ceja="Las piezas básicas · paso a paso", titulo="Cómo softmax convierte puntuaciones en porcentajes",
              intro_titulo="Pulsa «Siguiente» para convertir 6 puntuaciones en porcentajes",
              intro_texto=f"Tras «{TEXTO}», el modelo entrenado da una puntuación a cada palabra posible. Tomamos las {N} más altas y vemos cómo softmax las convierte en porcentajes que suman 100 %.",
              efecto_titulo="Las palabras candidatas", leyenda=(("par", "lo que se calcula ahora"), ("fus", "ya calculado")),
              paneles=(("Las cuentas, palabra a palabra", "Restar el máximo, exponencial y dividir por la suma."), ("Los porcentajes", "Lo que sale.")),
              modo_bloque="Cuenta", modo_seccion="Etapa", secciones=("Restar el máximo", "Exponencial", "Dividir"),
              descripcion="Vas a ver cómo el modelo convierte sus puntuaciones en probabilidades.")
    maximo = max(s)
    restadas = [v - maximo for v in s]
    exps = [math.exp(v) for v in restadas]
    suma = sum(exps)
    p = [v / suma for v in exps]
    filas = lambda col, marca=None, hechas=(): "".join(f'<div style="margin:3px 0">{piezas([w])} {col[k]}</div>' for k, w in enumerate(palabras))
    def tabla(etapa, k=None):
        out = []
        for j, w in enumerate(palabras):
            partes = [f"s = {num(s[j])}"]
            if etapa >= 1: partes.append(f"s − máx = {num(restadas[j])}")
            if etapa >= 2 and (k is None or j <= k): partes.append(f"exp = {num(exps[j], 4)}")
            if etapa >= 3 and (k is None or j <= k): partes.append(f"÷ {num(suma, 4)} = <b>{p[j] * 100:.2f} %</b>")
            cls = "par" if j == k else ""
            out.append(f'<div class="fila-p {"ahora" if j == k else ""}"><span class="marca">{"▸" if j == k else ""}</span><span>{piezas([w], [cls])} <span style="font:12px var(--mono)">{" · ".join(partes)}</span></span><span class="n"></span></div>')
        return "".join(out)
    vs = lambda **k: [("Puntuaciones", "inputs", vector(s, d=2)), ("Máximo", "max", k.get("m", "")), ("Suma de exponenciales", "sum", k.get("sum", ""))]
    efecto = lambda: piezas(palabras, peq=False)
    t.paso("shifted = inputs - inputs.max(", f"Busca la más alta ({maximo:.3f}) y la resta a todas",
           f"Restar el máximo no cambia el resultado (se cancela arriba y abajo) pero evita números gigantes: e<sup>{maximo:.1f}</sup> ya es {math.exp(maximo):,.0f}. Ahora la más alta vale 0 y las demás son negativas.".replace(",", "."),
           fase="Restar el máximo", seccion=0, para="seccion", efecto=efecto(), vars=vs(m=num(maximo)), paneles=(tabla(1), '<div class="vacio">Aún no.</div>'), cambia=(True, False))
    for k in range(N):
        t.paso("exponentials = torch.exp(shifted)", f"e elevado a {restadas[k]:.3f} = {exps[k]:.4f}", f"La exponencial hace todo positivo y exagera las diferencias: lo que estaba 1 punto por debajo queda ~2,7 veces más pequeño. Palabra «{palabras[k]}».",
               fase="Exponencial", seccion=1, para="seccion" if k == N - 1 else "linea", efecto=efecto(), vars=vs(m=num(maximo)), paneles=(tabla(2, k), '<div class="vacio">Aún no.</div>'), cambia=(True, False),
               resumen={"seccion": ("Exponencial de cada una", "e elevado a cada puntuación ya restada: " + " · ".join(f"{w} {num(x, 4)}" for w, x in zip(palabras, exps)) + ".")})
    for k in range(N):
        t.paso("return exponentials / exponentials.sum(", f"«{palabras[k]}»: {exps[k]:.4f} ÷ {suma:.4f} = {p[k] * 100:.2f} %",
               f"Divide por la suma de todas las exponenciales ({num(suma, 4)}): así todos los porcentajes suman 100 %." + (" Era la última." if k == N - 1 else ""),
               fase="Dividir", seccion=2, para="seccion" if k == N - 1 else "linea", efecto=efecto(), vars=vs(m=num(maximo), sum=num(suma, 4)),
               paneles=(tabla(3, k), barras([{"etiqueta": piezas([w], ["par"] if j == k else None), "valor": p[j] if j <= k else 0, "texto": f"{p[j] * 100:.2f} %" if j <= k else "", "cls": "cambia" if j == k else ""} for j, w in enumerate(palabras)], maximo=1)),
               cambia=(True, True), resumen={"seccion": ("Los porcentajes", " · ".join(f"{w} {x * 100:.2f} %" for w, x in zip(palabras, p)) + f". Entre estas {N} suman 100 %; con las 10.000 a la vez, la coma se queda con el 98,9 %.")})
    real = softmax(torch.tensor(s), dim=-1).tolist()
    assert all(abs(a - b) < 1e-6 for a, b in zip(real, p)), "no coincide con softmax"
    return t
