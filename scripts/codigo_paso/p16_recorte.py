"""16 · clip_gradient_norm: frenar todos los gradientes si su tamaño total pasa de 1."""

import math

import torch
from motor import Traza, barras, formula, num, vector

from llm.generate import load_trained_model
from llm.training.loss import cross_entropy
from llm.training.optimizer import clip_gradient_norm

TEXTO = "Once upon a time, a girl named Zuzanna found a shiny key under the old oak tree."


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    ids = torch.tensor([tok.encode(TEXTO)])
    cross_entropy(model(ids[:, :-1]), ids[:, 1:]).backward()
    nombres = [n for n, p in model.named_parameters() if p.grad is not None]
    grads = [p.grad.clone() for n, p in model.named_parameters() if p.grad is not None]
    cuadrados = [float(g.double().pow(2).sum()) for g in grads]
    total = math.sqrt(sum(cuadrados))
    escala = min(1.0, 1.0 / (total + 1e-6))
    def corto(nombre: str) -> str:
        traduce = {"token_embeddings.weight": "Embedding", "output_layer.weight": "capa de salida", "final_norm.weight": "norma final"}
        if nombre in traduce:
            return traduce[nombre]
        partes = nombre.split(".")  # layers.0.attention.q_proj.weight
        pieza = {"attention_norm": "norma 1", "feed_forward_norm": "norma 2", "q_proj": "W_Q", "k_proj": "W_K", "v_proj": "W_V", "output_proj": "W_O", "w1": "SwiGLU w1", "w2": "SwiGLU w2", "w3": "SwiGLU w3"}
        clave = partes[-2] if partes[-2] in pieza else partes[2]
        return f"bloque {int(partes[1]) + 1} · {pieza.get(clave, clave)}"
    t = Traza(slug="recorte", archivo="src/llm/training/optimizer.py", funcion="clip_gradient_norm",
              ceja="Aprender · paso a paso", titulo="Cómo se frena un paso demasiado grande",
              intro_titulo=f"Pulsa «Siguiente» para recortar los gradientes del modelo real",
              intro_texto=f"El modelo entrenado leyó una frase rara («Zuzanna», «oak»…) y calculó un gradiente para cada uno de sus {len(grads)} grupos de pesos. Vemos su tamaño total y si hay que frenarlos.",
              efecto_titulo="Los grupos de pesos del modelo", leyenda=(("par", "el grupo que se suma ahora"), ("fus", "ya sumado")),
              paneles=(("Tamaño de cada grupo", "Suma de sus gradientes al cuadrado."), ("Las cuentas", "")),
              modo_bloque="Grupo", modo_seccion="Etapa", secciones=("Medir", "Recortar"),
              descripcion="Vas a ver la protección que impide que un lote raro estropee lo aprendido.")
    acum = 0.0
    def panel(k):
        return barras([{"etiqueta": f'<span class="pz peq {"par" if j == k else ""}">{corto(nombres[j])}</span>', "valor": cuadrados[j] if j <= k else 0, "texto": f"{cuadrados[j]:.4f}" if j <= k else "", "cls": "cambia" if j == k else ""} for j in range(len(grads))], maximo=max(cuadrados))
    efecto = lambda k: vector([corto(n) for n in nombres][:8] + ["…"], marcas={k} if k < 8 else (), nuevas=set(range(min(k, 8))))
    vs = lambda **x: [("Grupos", "gradients", str(len(grads))), ("Suma de cuadrados", "Σ g²", x.get("s", "")), ("Norma", "total_norm", x.get("n", "")), ("Factor", "scale", x.get("f", ""))]
    t.paso("gradients = [parameter.grad for parameter in parameters", f"Junta los {len(grads)} gradientes", "Uno por cada grupo de pesos (la tabla Embedding, cada matriz de cada bloque, cada norma…). Juntos, como si fueran un único vector gigante de 3,4 millones de números.",
           seccion=0, efecto=efecto(-1), vars=vs(), paneles=('<div class="vacio">Aún no se ha medido nada.</div>', ""))
    for k, c in enumerate(cuadrados):
        acum += c
        t.paso("total_norm = torch.sqrt(sum(gradient.pow(2).sum().double()", f"{corto(nombres[k])}: suma {c:.4f}", f"Eleva al cuadrado todos los gradientes de este grupo y los suma: {c:.4f}. Llevamos {acum:.4f}. (Las sumas, en 64 bits, como antes de la fase 3.)",
               seccion=0, para="seccion" if k == len(cuadrados) - 1 else "bloque", efecto=efecto(k), vars=vs(s=num(acum, 4)), paneles=(panel(k), formula(f"Σ g² = <b>{acum:.4f}</b>")), cambia=(True, True),
               resumen={"seccion": (f"El tamaño total: √{sum(cuadrados):.3f} = {total:.3f}", f"Sumados los cuadrados de los {len(grads)} grupos: {sum(cuadrados):.4f}. Su raíz es la norma global: {total:.4f}.")})
    t.paso("total_norm = torch.sqrt(sum(gradient.pow(2).sum().double()", f"La raíz: norma = {total:.4f}", f"√{sum(cuadrados):.4f} = {total:.4f}. Es el tamaño del paso que querría dar todo el modelo a la vez.",
           seccion=1, efecto=efecto(len(grads)), vars=vs(s=num(sum(cuadrados), 4), n=num(total, 4)), paneles=(panel(len(grads) - 1), formula(f"norma = √{sum(cuadrados):.4f} = <b>{total:.4f}</b>")))
    t.paso("scale = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)", f"Factor: mín(1, 1 / {total:.3f}) = {escala:.4f}",
           f"Si la norma pasa de 1, todos los gradientes se multiplican por 1/norma para que valga 1. Aquí {total:.3f} &gt; 1, así que se frenan: × {escala:.4f}." if total > 1 else "La norma ya es menor que 1: el factor es 1 y nada cambia.",
           seccion=1, efecto=efecto(len(grads)), vars=vs(s=num(sum(cuadrados), 4), n=num(total, 4), f=num(escala, 4)), paneles=(panel(len(grads) - 1), formula(f"factor = mín(1, 1 / {total:.4f}) = <b>{escala:.4f}</b>")))
    g0 = grads[0].flatten()[:4].tolist()
    t.paso("gradient.mul_(scale)", "Multiplica todos los gradientes por el factor", f"Todos en la misma proporción: la dirección no cambia, solo el tamaño. Por ejemplo, los primeros del Embedding: {vector(g0, d=4)} → {vector([x * escala for x in g0], d=4)}.",
           seccion=1, efecto=efecto(len(grads)), vars=vs(s=num(sum(cuadrados), 4), n=num(total, 4), f=num(escala, 4)), paneles=(panel(len(grads) - 1), formula(f"g ← g · {escala:.4f}")))
    norma_real = clip_gradient_norm(model.parameters(), 1.0)
    assert abs(norma_real - total) < 1e-4 and torch.allclose(model.token_embeddings.weight.grad, grads[0] * escala, atol=1e-7), "no coincide con clip_gradient_norm"
    t.paso("return total_norm.item()", f"Devuelve la norma original: {total:.4f}", "Para apuntarla en las métricas. Es la única vez que se le pide un número a la GPU: así no la frena 30 veces por paso.",
           seccion=1, para="seccion", efecto=efecto(len(grads)), vars=vs(s=num(sum(cuadrados), 4), n=num(total, 4), f=num(escala, 4)), paneles=(panel(len(grads) - 1), formula(f"tras recortar, la norma vale <b>{total * escala:.4f}</b>")))
    return t
