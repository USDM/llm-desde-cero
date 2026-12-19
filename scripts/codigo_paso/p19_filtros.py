"""19 · filter_logits: top-k y top-p, quitar las palabras improbables."""

import torch
from motor import Traza, barras, formula, num, piezas

from llm.generate import load_trained_model
from llm.model.generation import filter_logits
from llm.model.layers import softmax

TEXTO, K, P, N = "Once upon a time, there was a little", 5, 0.9, 10


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    with torch.no_grad():
        logits = model(torch.tensor([tok.encode(TEXTO)]))[0, -1]
    ver = lambda i: tok.vocab[int(i)].decode().replace(" ", "␣")
    order = logits.argsort(descending=True)[:N].tolist()
    t = Traza(slug="filtros", archivo="src/llm/model/generation.py", funcion="filter_logits",
              ceja="Generar · paso a paso", titulo="Cómo se quitan las palabras improbables",
              intro_titulo=f"Pulsa «Siguiente» para aplicar top-k {K} y top-p {P}",
              intro_texto=f"Tras «{TEXTO}», el modelo da un porcentaje a cada palabra. Los filtros, antes de elegir, dejan solo las {K} mejores (top-k) y, de esas, las que hacen falta para sumar el {P * 100:.0f} % (top-p). Las quitadas pasan a −∞, es decir, 0 %.",
              efecto_titulo="El texto", leyenda=(("par", "lo que se mira ahora"), ("fus", "sigue en juego")),
              paneles=(("Las 10 favoritas", "Porcentaje sin filtros y si siguen en juego."), ("Las cuentas", "")),
              modo_bloque="Palabra", modo_seccion="Filtro", secciones=("Comprobar", "top-k", "top-p"),
              descripcion="Vas a ver los dos filtros que evitan que salgan palabras absurdas.")
    p0 = softmax(logits, dim=-1)
    def panel(vivas, marca=None, texto=None):
        return barras([{"etiqueta": piezas([ver(i)], ["par"] if i == marca else (["fus"] if i in vivas else None)), "valor": p0[i].item() if i in vivas else 0.0001,
                        "texto": (texto or {}).get(i, f"{p0[i].item() * 100:.2f} %" if i in vivas else "fuera"), "cls": "cambia" if i == marca else ("" if i in vivas else "pend")} for i in order], maximo=p0[order[0]].item())
    ef = piezas([ver(i) for i in tok.encode(TEXTO)], peq=False)
    todas = set(order)
    vs = lambda **x: [("top-k", "top_k", str(K)), ("top-p", "top_p", str(P)), ("Quedan", "", x.get("q", "10.000"))]
    t.paso("if top_k is not None and top_k < 1:", f"¿top_k ≥ 1? Sí ({K})", "Un top-k de 0 no tendría sentido: daría un error claro.", seccion=0, efecto=ef, vars=vs(), paneles=(panel(todas),))
    t.paso("if top_p is not None and not 0 < top_p <= 1:", f"¿top_p entre 0 y 1? Sí ({P})", "Igual con top-p.", seccion=0, efecto=ef, vars=vs(), paneles=(panel(todas),))
    t.paso("filtered = logits.clone()", "Trabaja sobre una copia", "No toca las puntuaciones originales.", seccion=0, para="seccion", efecto=ef, vars=vs(), paneles=(panel(todas),))
    kth = logits.topk(K).values[-1].item()
    t.paso("kth_best = filtered.topk(top_k).values[-1]", f"La {K}.ª mejor puntuación: {kth:.3f}", f"Ordena las puntuaciones y mira la de la {K}.ª: «{ver(order[K - 1])}» con {kth:.3f}.",
           seccion=1, efecto=ef, vars=vs(), paneles=(panel(todas, order[K - 1]), formula(f"k-ésima = <b>{kth:.3f}</b>")), cambia=(True, True))
    vivas_k = set(order[:K])
    t.paso("filtered[filtered < kth_best] = float(\"-inf\")", f"Todo lo que está por debajo, a −∞: quedan {K}", f"Las demás {10000 - K:,} palabras pasan a −∞ (0 %). Siguen en juego: {', '.join(ver(i) for i in order[:K])}.".replace(",", "."),
           seccion=1, para="seccion", efecto=ef, vars=vs(q=str(K)), paneles=(panel(vivas_k), formula(f"quedan <b>{K}</b> de 10.000")), cambia=(True, True))
    pk = softmax(torch.where(logits >= kth, logits, torch.tensor(float("-inf"))), dim=-1)
    texto_k = {i: f"{pk[i].item() * 100:.2f} %" for i in vivas_k}
    t.paso("probabilities = softmax(filtered, dim=-1)", "Reparte el 100 % entre las que quedan", "Al quitar la cola, cada una sube en proporción: " + ", ".join(f"{ver(i)} {pk[i].item() * 100:.1f} %" for i in order[:K]) + ".",
           seccion=2, efecto=ef, vars=vs(q=str(K)), paneles=(panel(vivas_k, texto=texto_k), formula("porcentajes recalculados entre las " + str(K))), cambia=(True, True))
    sp, idx = pk.sort(descending=True)
    antes = sp.cumsum(-1) - sp
    acumulado = 0.0
    vivas = set()
    for r in range(K):
        i = idx[r].item()
        quitar = antes[r].item() >= P
        if not quitar:
            vivas.add(i)
        t.paso("remove_sorted = sum_before >= top_p", f"«{ver(i)}»: las anteriores suman {antes[r].item() * 100:.1f} % → " + ("se quita" if quitar else "se queda"),
               f"Lo que suman las palabras que van antes de «{ver(i)}» es {antes[r].item() * 100:.1f} %. " + (f"Ya llega al {P * 100:.0f} %: esta sobra." if quitar else f"Aún no llega al {P * 100:.0f} %: se queda."),
               seccion=2, para="bloque", efecto=ef, vars=vs(q=str(len(vivas))), paneles=(panel(vivas_k, i, texto_k), formula(f"suma de las anteriores = {antes[r].item():.3f} {'≥' if quitar else '&lt;'} {P}")), cambia=(True, True))
    real = filter_logits(logits, K, P)
    assert {int(i) for i in torch.isfinite(real).nonzero().flatten()} == vivas, "no coincide con filter_logits"
    t.paso("return filtered", f"Quedan {len(vivas)} palabras", f"Con top-k {K} y top-p {P} siguen en juego: {', '.join(ver(i) for i in sorted(vivas, key=lambda i: -logits[i].item()))}. El azar elegirá entre ellas.",
           seccion=2, para="seccion", efecto=ef, vars=vs(q=str(len(vivas))), paneles=(panel(vivas, texto={i: texto_k[i] for i in vivas}), formula(f"quedan <b>{len(vivas)}</b>")))
    return t
