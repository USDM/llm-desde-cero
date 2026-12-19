"""21 · perplexity: ventanas de validación → pérdida media → e elevado a ella."""

import math

import numpy as np
import torch
from motor import Traza, barras, formula, num, piezas

from llm.evaluation import perplexity
from llm.generate import load_trained_model
from llm.training.data import load_tokens
from llm.training.loss import cross_entropy

VENTANAS, LOTE = 4, 2


def construir() -> Traza:
    model, tok, _ = load_trained_model(__import__("pathlib").Path("runs/tiny"), None)
    tokens = load_tokens("data/tinystories-valid/val.npy")
    C = model.context_length
    ver = lambda i: tok.vocab[int(i)].decode().replace(" ", "␣").replace("\n", "⏎")
    t = Traza(slug="perplejidad", archivo="src/llm/evaluation.py", funcion="perplexity",
              ceja="Evaluar · paso a paso", titulo="Cómo se calcula la perplejidad",
              intro_titulo=f"Pulsa «Siguiente» para medir el modelo con {VENTANAS} ventanas de validación",
              intro_texto=f"Se cortan los cuentos de validación (que el modelo nunca usó para aprender) en ventanas de {C} piezas, siempre las mismas, se mide la pérdida de todas sus predicciones y se eleva e a la media. Aquí {VENTANAS} ventanas en lotes de {LOTE} (la evaluación real usa 512).",
              efecto_titulo="El principio de cada ventana", leyenda=(("par", "el lote que se mide"), ("fus", "ya medido")),
              paneles=(("Pérdida de cada lote", "La media de sus predicciones."), ("Las cuentas", "")),
              modo_bloque="Lote", modo_seccion="Etapa", secciones=("Preparar", "Medir", "Resultado"),
              descripcion="Vas a ver de dónde sale el número que dice lo bien que escribe el modelo.")
    ef = lambda act=(), hechas=(): "".join(f'<div style="margin:2px 0">{piezas([f"ventana {w}"], ["par" if w in act else ("fus" if w in hechas else "")])} {piezas([ver(x) for x in tokens[w * C: w * C + 8]], ["par" if w in act else ("fus" if w in hechas else "")] * 8)} …</div>' for w in range(VENTANAS))
    total_loss, total_pred = 0.0, 0
    lotes = []
    vs = lambda **x: [("Ventana", "context_length", str(C)), ("Ventanas", "windows", x.get("w", "")), ("Suma de pérdidas", "total_loss", x.get("l", "")), ("Predicciones", "total_predictions", x.get("p", ""))]
    pan = lambda k=None: barras([{"etiqueta": piezas([f"lote {j + 1}"], ["par"] if j == k else None), "valor": l, "texto": num(l, 4), "cls": "cambia" if j == k else ""} for j, l in enumerate(lotes)], maximo=5) if lotes else '<div class="vacio">Aún no se ha medido nada.</div>'
    t.paso("context_length = window or model.context_length", f"Ventanas de {C} piezas", f"Lo que el modelo puede leer de una vez. Con «window» se pueden usar más cortas para comparar modelos de contexto distinto.", seccion=0, efecto=ef(), vars=vs(), paneles=(pan(), ""))
    disp = (len(tokens) - 1) // C
    t.paso("available_windows = (len(tokens) - 1) // context_length", f"Caben {disp:,} ventanas".replace(",", "."), f"({len(tokens):,} − 1) / {C} = {disp:,}: cada ventana necesita una pieza más, el objetivo de su última posición.".replace(",", "."), seccion=0, efecto=ef(), vars=vs(), paneles=(pan(), ""))
    t.paso("windows = min(number_of_windows, available_windows)", f"Usa las primeras {VENTANAS}", "Siempre las primeras: así dos modelos hacen exactamente las mismas predicciones y sus números se pueden comparar.",
           seccion=0, para="seccion", efecto=ef(), vars=vs(w=str(VENTANAS)), paneles=(pan(), ""))
    for b, first in enumerate(range(0, VENTANAS, LOTE)):
        ws = list(range(first, min(first + LOTE, VENTANAS)))
        starts = np.array(ws) * C
        chunks = torch.from_numpy(tokens[starts[:, None] + np.arange(C + 1)].astype(np.int64))
        x, y = chunks[:, :-1], chunks[:, 1:]
        with torch.no_grad():
            l = cross_entropy(model(x), y).item()
        n = y.numel()
        t.paso("starts = np.arange(first_window", f"Lote {b + 1}: ventanas {ws[0]} y {ws[-1]}", f"Empiezan en las posiciones {', '.join(map(str, starts))}: sin solaparse.", seccion=1, efecto=ef(ws, range(first)), vars=vs(w=str(VENTANAS), l=num(total_loss, 2), p=str(total_pred)), paneles=(pan(), ""))
        t.paso("inputs, targets = chunks[:, :-1], chunks[:, 1:]", f"Entrada y objetivo: {LOTE} × {C}", "Como en el entrenamiento: el objetivo de cada posición es la pieza siguiente.", seccion=1, efecto=ef(ws, range(first)), vars=vs(w=str(VENTANAS), l=num(total_loss, 2), p=str(total_pred)), paneles=(pan(), ""))
        lotes.append(l)
        total_loss += l * n
        total_pred += n
        t.paso("total_loss += cross_entropy(model(inputs), targets).item() * predictions", f"Lote {b + 1}: pérdida media {l:.4f}",
               f"El modelo predice las {n} posiciones; la pérdida media del lote es {l:.4f}. Se multiplica por {n} para sumar bien aunque los lotes tuvieran tamaños distintos: suma = {total_loss:.2f}.",
               seccion=1, para="bloque" if first + LOTE < VENTANAS else "seccion", efecto=ef(ws, range(first)), vars=vs(w=str(VENTANAS), l=num(total_loss, 2), p=str(total_pred)),
               paneles=(pan(b), formula(f"{l:.4f} × {n} = {l * n:.2f} → suma = <b>{total_loss:.2f}</b>")), cambia=(True, True),
               resumen={"seccion": ("Medidos todos los lotes", f"Suma de pérdidas {total_loss:.2f} en {total_pred} predicciones.")})
    media = total_loss / total_pred
    t.paso("mean_loss = total_loss / total_predictions", f"Pérdida media: {media:.4f}", f"{total_loss:.2f} / {total_pred} = {media:.4f}.", seccion=2, efecto=ef((), range(VENTANAS)), vars=vs(w=str(VENTANAS), l=num(total_loss, 2), p=str(total_pred)), paneles=(pan(), formula(f"media = <b>{media:.4f}</b>")))
    pp = math.exp(media)
    real = perplexity(model, tokens, VENTANAS, batch_size=LOTE)
    assert abs(real[0] - media) < 1e-5 and abs(real[1] - pp) < 1e-3, "no coincide con perplexity"
    t.paso("return mean_loss, math.exp(mean_loss)", f"Perplejidad: e^{media:.3f} = {pp:.1f}",
           f"«El modelo duda como si eligiera entre {pp:.0f} palabras». Con las 512 ventanas de la evaluación real sale 23,6; el modelo sin entrenar, ≈ 10.000 (todo el vocabulario).",
           seccion=2, para="seccion", efecto=ef((), range(VENTANAS)), vars=vs(w=str(VENTANAS), l=num(total_loss, 2), p=str(total_pred)), paneles=(pan(), formula(f"perplejidad = e<sup>{media:.4f}</sup> = <b>{pp:.2f}</b>")))
    return t
