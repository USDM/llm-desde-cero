"""18 · choose_next_token: temperatura, porcentajes, acumulado y azar."""

import torch
from motor import Traza, barras, formula, num, piezas, vector

from llm.generate import load_trained_model
from llm.model.generation import choose_next_token
from llm.model.layers import softmax

TEXTO, T, SEMILLA, N = "Once upon a time, there was a little", 0.8, 3, 8


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    with torch.no_grad():
        logits = model(torch.tensor([tok.encode(TEXTO)]))[0, -1]
    ver = lambda i: tok.vocab[int(i)].decode().replace(" ", "␣")
    scaled = logits / T
    p = softmax(scaled, dim=-1)
    order = p.argsort(descending=True)[:N].tolist()
    cum = p.cumsum(-1)
    gen = torch.Generator().manual_seed(SEMILLA)
    u = torch.rand(1, generator=gen).item()
    elegido = int(torch.searchsorted(cum, torch.tensor([u])))
    real = choose_next_token(logits, T, torch.Generator().manual_seed(SEMILLA))
    assert real == elegido, "no coincide con choose_next_token"
    inicio = (cum[elegido] - p[elegido]).item()
    t = Traza(slug="elegir-palabra", archivo="src/llm/model/generation.py", funcion="choose_next_token",
              ceja="Generar · paso a paso", titulo="Cómo el modelo elige la palabra siguiente",
              intro_titulo=f"Pulsa «Siguiente» para elegir la palabra que sigue a «{TEXTO}»",
              intro_texto=f"El modelo entrenado da una puntuación a cada una de las 10.000 palabras. Con temperatura {T} y una semilla fija, vemos cómo se convierte en porcentajes y cómo el azar elige una.",
              efecto_titulo="El texto hasta ahora", leyenda=(("par", "lo que se calcula ahora"), ("fus", "la elegida")),
              paneles=(("Las favoritas", f"Las {N} con más porcentaje (de 10.000)."), ("La regla de 0 a 1", "Cada palabra ocupa un tramo tan largo como su porcentaje.")),
              modo_bloque="Etapa", modo_seccion="Etapa", secciones=("Temperatura", "Porcentajes", "Azar"),
              descripcion="Vas a ver cómo el modelo convierte sus apuestas en una palabra concreta.")
    ef = lambda fin=False: piezas(tok.encode(TEXTO) and [ver(i) for i in tok.encode(TEXTO)] + ([ver(elegido)] if fin else []), [""] * len(tok.encode(TEXTO)) + (["fus"] if fin else []), peq=False)
    top = lambda key, marca=None: barras([{"etiqueta": piezas([ver(i)], ["par"] if i == marca else None), "valor": key(i), "texto": (f"{key(i) * 100:.2f} %" if key is not None else ""), "cls": "gana" if i == marca else ""} for i in order], maximo=max(key(i) for i in order))
    regla = lambda: formula(" · ".join(f"{ver(i)} [{(cum[i] - p[i]).item():.3f} – {cum[i].item():.3f})" for i in sorted(order, key=lambda i: cum[i].item())[:6]) + " …")
    vs = lambda **x: [("Temperatura", "temperature", str(T)), ("Azar", "random_point", x.get("u", "")), ("Elegida", "chosen", x.get("c", ""))]
    t.paso("if temperature == 0:", f"¿Temperatura 0? No, {T}", "Con temperatura 0 elegiría siempre la más probable, sin azar. Con 0,8 habrá azar.",
           seccion=0, efecto=ef(), vars=vs(), paneles=(barras([{"etiqueta": piezas([ver(i)]), "valor": logits[i].item(), "texto": num(logits[i].item())} for i in order]), '<div class="vacio">Aún no.</div>'))
    t.paso("scaled = logits / temperature", f"Divide las puntuaciones entre {T}", f"Con temperatura menor que 1 las diferencias crecen: la favorita gana todavía más peso. «{ver(order[0])}»: {logits[order[0]].item():.3f} / {T} = {scaled[order[0]].item():.3f}.",
           seccion=0, para="seccion", efecto=ef(), vars=vs(), paneles=(barras([{"etiqueta": piezas([ver(i)]), "valor": scaled[i].item(), "texto": num(scaled[i].item())} for i in order]), '<div class="vacio">Aún no.</div>'), cambia=(True, False))
    t.paso("probabilities = softmax(scaled, dim=-1)", f"Porcentajes: «{ver(order[0])}» {p[order[0]].item() * 100:.1f} %", "softmax convierte las 10.000 puntuaciones en porcentajes que suman 100 % (página de softmax).",
           seccion=1, efecto=ef(), vars=vs(), paneles=(top(lambda i: p[i].item()), '<div class="vacio">Aún no.</div>'), cambia=(True, False))
    t.paso("cumulative = probabilities.cumsum(dim=-1)", "Los pone en fila en una regla de 0 a 1", "El acumulado: cada palabra ocupa un tramo tan largo como su porcentaje. Las probables, tramos largos; las raras, tramos diminutos.",
           seccion=1, para="seccion", efecto=ef(), vars=vs(), paneles=(top(lambda i: p[i].item()), regla()), cambia=(False, True))
    t.paso("random_point = torch.rand(1, generator=generator)", f"Lanza el azar: {u:.4f}", "Un número al azar entre 0 y 1. Con la misma semilla, siempre el mismo (así se puede repetir un cuento).",
           seccion=2, efecto=ef(), vars=vs(u=num(u, 4)), paneles=(top(lambda i: p[i].item()), regla() + formula(f"azar = <b>{u:.4f}</b>")), cambia=(False, True))
    t.paso("chosen = int(torch.searchsorted(cumulative, random_point))", f"Cae en el tramo de «{ver(elegido)}»",
           f"{u:.4f} está entre {inicio:.4f} y {cum[elegido].item():.4f}: el tramo de «{ver(elegido)}» ({p[elegido].item() * 100:.1f} %).",
           seccion=2, efecto=ef(), vars=vs(u=num(u, 4), c=piezas([ver(elegido)], ["fus"])), paneles=(top(lambda i: p[i].item(), elegido), regla() + formula(f"{inicio:.4f} ≤ <b>{u:.4f}</b> &lt; {cum[elegido].item():.4f} → <b>{ver(elegido)}</b>")), cambia=(True, True))
    t.paso("return min(chosen, len(probabilities) - 1)", f"Devuelve «{ver(elegido)}»", "La palabra elegida se añade al texto y se vuelve a empezar para la siguiente.",
           seccion=2, para="seccion", efecto=ef(True), vars=vs(u=num(u, 4), c=piezas([ver(elegido)], ["fus"])), paneles=(top(lambda i: p[i].item(), elegido), regla()))
    return t
