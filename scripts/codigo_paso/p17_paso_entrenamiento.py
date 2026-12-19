"""17 · train_one_step: un paso de entrenamiento entero, con el modelo real."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from motor import Traza, formula, num, piezas, vector

from llm.generate import load_trained_model
from llm.training.checkpoint import read_checkpoint
from llm.training.data import get_batch, load_tokens
from llm.training.loop import TrainingSettings, train_one_step
from llm.training.loss import cross_entropy
from llm.training.optimizer import AdamW, clip_gradient_norm, cosine_learning_rate

RUN = Path("runs/tiny")


def preparar():
    run = json.loads((RUN / "run.json").read_text())
    s = TrainingSettings(**{**run["settings"], "betas": tuple(run["settings"]["betas"])})
    model, tok, step = load_trained_model(RUN, None)
    ck = read_checkpoint(sorted(RUN.glob("step_*.pt"))[-1])
    opt = AdamW(model.parameters(), learning_rate=s.max_learning_rate, betas=s.betas, weight_decay=s.weight_decay)
    opt.load_state_dict(ck["optimizer"])
    return model, tok, opt, s, step


def construir() -> Traza:
    tokens = load_tokens("data/tinystories-valid/train.npy")
    model, tok, opt, s, step = preparar()
    ver = lambda i: tok.vocab[int(i)].decode().replace(" ", "␣").replace("\n", "⏎")
    w_antes = model.token_embeddings.weight[473, :4].detach().clone()
    t = Traza(slug="paso-entrenamiento", archivo="src/llm/training/loop.py", funcion="train_one_step",
              ceja="Aprender · paso a paso", titulo="Un paso de entrenamiento, de principio a fin",
              intro_titulo=f"Pulsa «Siguiente» para dar el paso {step + 1} al modelo entrenado",
              intro_texto=f"Partimos del modelo guardado tras {step} pasos, con su AdamW. Un paso: ajustar el learning rate, sacar un lote de {s.batch_size} trozos de {model.context_length} piezas, medir el error, calcular gradientes, recortarlos y corregir los 3,4 millones de pesos.",
              efecto_titulo="El primer trozo del lote (las primeras 16 piezas)", leyenda=(("par", "lo que lee"), ("fus", "lo que debería adivinar")),
              paneles=(("Lo que va pasando", "Cada etapa del paso, con su número real."), ("", "")),
              modo_bloque="Etapa", modo_seccion="Parte", secciones=("Preparar", "Medir", "Corregir"),
              descripcion="Vas a ver un paso entero del bucle que, repetido 702 veces, enseñó a escribir al modelo.")
    hist = []
    vs = lambda **x: [("Paso", "step", str(step)), ("Learning rate", "learning_rate", x.get("lr", "")), ("Pérdida", "loss", x.get("loss", "")), ("Norma", "clip", x.get("n", ""))]
    gen = torch.Generator().manual_seed(2026)
    def add(linea, titulo, texto, sec, para="linea", ef="", **k):
        hist.append(f"<b>{titulo}</b>")
        t.paso(linea, titulo, texto, seccion=sec, para=para, efecto=ef, vars=vs(**k), paneles=("".join(f'<div class="fila-p {"ahora" if i == len(hist) - 1 else "hecha"}"><span class="marca">{"▸" if i == len(hist) - 1 else "✓"}</span><span>{h}</span><span class="n"></span></div>' for i, h in enumerate(hist)),), cambia=(True, False))
    device = torch.device("cpu")
    add("device = device or model_device(model)", "Dónde calcular: la CPU", "Aquí no hay GPU: el modelo está en la CPU y el lote irá allí.", 0)
    lr = cosine_learning_rate(step, s.max_learning_rate, s.min_learning_rate, s.warmup_steps, s.total_steps)
    opt.learning_rate = lr
    add("optimizer.learning_rate = cosine_learning_rate(", f"Learning rate del paso {step}: {lr:.6f}", f"Ya calentó (100 pasos) y va bajando en coseno: {lr:.6f}.", 0, lr=num(lr, 6))
    x, y = get_batch(tokens, s.batch_size, model.context_length, gen)
    ef = piezas([ver(i) for i in x[0][:16]], ["par"] * 16) + piezas([ver(i) for i in y[0][15:16]], ["fus"])
    add("inputs, targets = get_batch(", f"Saca un lote: {s.batch_size} × {model.context_length}", f"{s.batch_size} trozos al azar de {model.context_length} piezas: {s.batch_size * model.context_length:,} preguntas con respuesta.".replace(",", "."), 0, ef=ef, lr=num(lr, 6))
    add("inputs, targets = inputs.to(device", "Lo manda donde está el modelo", "En la GPU, aquí viajarían 32 KB; en la CPU no se mueve nada.", 0, para="seccion", ef=ef, lr=num(lr, 6))
    opt.zero_grad()
    add("optimizer.zero_grad()", "Borra los gradientes del paso anterior", "Si no, se sumarían a los nuevos.", 1, ef=ef, lr=num(lr, 6))
    logits = model(x)
    add("logits = model(inputs)", f"Predice: {tuple(logits.shape)}", "Para cada posición de cada trozo, una puntuación para cada una de las 10.000 palabras.", 1, ef=ef, lr=num(lr, 6))
    loss = cross_entropy(logits.float(), y)
    add("loss = cross_entropy(logits.float(), targets)", f"La pérdida: {loss.item():.4f}", f"La media de −ln p de la palabra correcta en las {s.batch_size * model.context_length:,} posiciones. Perplejidad e<sup>{loss.item():.2f}</sup> ≈ {math.exp(loss.item()):.0f}.".replace(",", "."), 1, ef=ef, lr=num(lr, 6), loss=num(loss.item(), 4))
    loss.backward()
    g = model.token_embeddings.weight.grad[473, :4].tolist()
    add("loss.backward()", "Calcula 3,4 millones de gradientes", f"Para cada peso, cuánto subiría la pérdida si subiera un poquito. Por ejemplo, los 4 primeros de la fila de «␣girl»: {vector(g, d=5)}.", 1, para="seccion", ef=ef, lr=num(lr, 6), loss=num(loss.item(), 4))
    norma = clip_gradient_norm(model.parameters(), s.grad_clip)
    add("clip_gradient_norm(model.parameters(), settings.grad_clip)", f"Recorte: norma {norma:.3f}", f"El tamaño total de los gradientes es {norma:.3f}" + (f": pasa de {s.grad_clip}, así que se frenan × {1 / norma:.3f}." if norma > s.grad_clip else f": menos de {s.grad_clip}, no se tocan."), 2, ef=ef, lr=num(lr, 6), loss=num(loss.item(), 4), n=num(norma, 3))
    opt.step()
    w_despues = model.token_embeddings.weight[473, :4].detach()
    add("optimizer.step()", "AdamW corrige todos los pesos", f"Cada peso se mueve un poquito. Los 4 primeros de «␣girl»: {vector(w_antes.tolist(), d=6)} → {vector(w_despues.tolist(), d=6)}.", 2, ef=ef, lr=num(lr, 6), loss=num(loss.item(), 4), n=num(norma, 3))
    add("return loss.item()", f"Devuelve la pérdida: {loss.item():.4f}", "El bucle la apunta en metrics.jsonl y pasa al paso siguiente con otro lote.", 2, para="seccion", ef=ef, lr=num(lr, 6), loss=num(loss.item(), 4), n=num(norma, 3))
    # comprobación: la función real, desde el mismo estado y con la misma semilla, da lo mismo
    m2, _, o2, s2, _ = preparar()
    real = train_one_step(m2, o2, tokens, s2, step, torch.Generator().manual_seed(2026))
    assert abs(real - loss.item()) < 1e-5 and torch.allclose(m2.token_embeddings.weight[473, :4], w_despues, atol=1e-7), "no coincide con train_one_step"
    return t
