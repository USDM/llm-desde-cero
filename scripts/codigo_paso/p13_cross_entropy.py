"""13 · cross_entropy: la pérdida, posición a posición."""

import math

import torch
from motor import Traza, barras, factor, formula, num, piezas, vector

from llm.generate import load_trained_model
from llm.training.loss import cross_entropy

TEXTO = "Once upon a time, there was a little girl named Lily."


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    ids = tok.encode(TEXTO)
    with torch.no_grad():
        logits = model(torch.tensor([ids[:-1]]))
    targets = torch.tensor([ids[1:]])
    real = cross_entropy(logits, targets).item()
    ver = lambda i: tok.vocab[int(i)].decode().replace(" ", "␣")
    flat = logits.reshape(-1, logits.shape[-1])
    n = flat.shape[0]
    largest = flat.max(dim=-1).values
    lse = largest + torch.log(torch.exp(flat - largest[:, None]).sum(dim=-1))
    correct = flat.gather(1, targets.reshape(-1, 1)).squeeze(1)
    perdidas = (lse - correct).tolist()
    assert abs(sum(perdidas) / n - real) < 1e-5, "no coincide con cross_entropy"
    t = Traza(slug="perdida", archivo="src/llm/training/loss.py", funcion="cross_entropy",
              ceja="Aprender · paso a paso", titulo="Cómo se mide el error del modelo",
              intro_titulo="Pulsa «Siguiente» para medir el error con una frase",
              intro_texto=f"El modelo entrenado lee «{TEXTO}». En cada posición dio una puntuación a cada una de las 10.000 palabras; la pérdida mira cuánto le dio a la correcta.",
              efecto_titulo="La frase: lo que lee y lo que debería adivinar", leyenda=(("par", "la posición que se mide"), ("fus", "ya medida")),
              paneles=(("La pérdida de cada posición", "−ln del porcentaje que dio a la correcta."), ("Las cuentas de esta posición", "Sin calcular los 10.000 porcentajes: un atajo exacto.")),
              modo_bloque="Posición", modo_seccion="Etapa", secciones=("Aplanar", "Medir cada posición", "Media"),
              descripcion="Vas a ver cómo un número resume lo bien o mal que adivina el modelo.")
    tira = lambda k=None: piezas([ver(i) for i in ids], ["par" if k is not None and j == k + 1 else ("fus" if k is not None and 0 < j <= k else "") for j in range(len(ids))], peq=False)
    def panel(k):
        return barras([{"etiqueta": piezas([f"{ver(ids[j])}→{ver(ids[j + 1])}"], ["par"] if j == k else None), "valor": perdidas[j] if j <= k else 0, "texto": num(perdidas[j]) if j <= k else "", "cls": "cambia" if j == k else ""} for j in range(n)], maximo=max(perdidas))
    vs = lambda **x: [("Vocabulario", "vocab_size", "10.000"), ("Posiciones", "flat_logits", f"{n} × 10.000"), ("Esta posición", "log_sum_exp − correct", x.get("p", "")), ("Media", "mean()", x.get("m", ""))]
    t.paso("flat_logits = logits.reshape(-1, vocab_size)", f"Pone las {n} posiciones en fila", "Da igual cuántas frases y posiciones haya: se aplanan en una lista de posiciones, cada una con sus 10.000 puntuaciones.",
           seccion=0, efecto=tira(), vars=vs(), paneles=('<div class="vacio">Aún no se ha medido nada.</div>', '<div class="vacio">—</div>'))
    t.paso("flat_targets = targets.reshape(-1)", "Y las respuestas correctas, igual", "Para cada posición, el número de la palabra que de verdad venía.",
           seccion=0, para="seccion", efecto=tira(), vars=vs(), paneles=('<div class="vacio">Aún no se ha medido nada.</div>', '<div class="vacio">—</div>'))
    for k in range(n):
        m, l, c = largest[k].item(), lse[k].item(), correct[k].item()
        cuentas = (formula(f"máximo = <b>{num(m)}</b> (para no desbordar)") + formula(f"log Σ e<sup>s</sup> = {num(m)} + ln Σ e<sup>s − máx</sup> = <b>{num(l)}</b>")
                   + formula(f"puntuación de «{ver(ids[k + 1])}» = <b>{num(c)}</b>") + formula(f"pérdida = {num(l)} − {factor(c)} = <b>{num(l - c)}</b> = −ln {math.exp(c - l) * 100:.2f} %"))
        t.paso("log_sum_exp = largest.squeeze(-1)", f"Tras «{ver(ids[k])}», ¿cuánto le dio a «{ver(ids[k + 1])}»? {math.exp(c - l) * 100:.1f} %",
               f"−ln p = log(Σ e<sup>todas</sup>) − puntuación de la correcta. La pérdida de esta posición es <b>{num(l - c)}</b>" + (": casi nada, acertó con seguridad." if l - c < 0.3 else (": alta, le dio poco." if l - c > 3 else ".")),
               fase="", seccion=1, para="seccion" if k == n - 1 else "bloque", efecto=tira(k), vars=vs(p=num(l - c)), paneles=(panel(k), cuentas), cambia=(True, True),
               resumen={"seccion": ("Todas las posiciones medidas", " · ".join(f"{ver(ids[j + 1])} {perdidas[j]:.2f}" for j in range(n)))})
    t.paso("return (log_sum_exp - correct_logit).mean()", f"La media: {real:.4f}",
           f"La pérdida es la media de las {n} posiciones: {real:.4f}. Su exponencial, e<sup>{real:.2f}</sup> = {math.exp(real):.1f}, es la perplejidad: «duda como si eligiera entre {math.exp(real):.0f} palabras». Entrenar consiste en bajar este número.",
           seccion=2, para="seccion", efecto=tira(n - 1), vars=vs(m=num(real, 4)), paneles=(panel(n - 1), formula(f"media = ({' + '.join(f'{x:.2f}' for x in perdidas)}) / {n} = <b>{real:.4f}</b>")))
    return t
