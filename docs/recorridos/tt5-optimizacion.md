# Recorrido — TK-transformer-5: el modelo mide su error y se corrige

> 🎬 **Explicación visual principal**: [`docs/visual/optimizacion.html`](../visual/optimizacion.html), una página con scroll por bloques.
> Se regenera con `uv run python scripts/visual_optimizacion.py ["tu frase"]`.
>
> Código: [`loss.py`](../../src/llm/training/loss.py) · [`optimizer.py`](../../src/llm/training/optimizer.py) · Issue #15 · Ficha: [Optimización](../sistema/infraestructura/optimizacion.md)

---

# Parte 1 — La fábrica (referencia)

## El mapa: las funciones del PR

| Estación | Función | Qué hace |
|---|---|---|
| 2 | `cross_entropy` | La pérdida: media de −log(% dado a la palabra correcta) |
| 3 | (PyTorch) `loss.backward()` | Un gradiente por parámetro |
| 4 | `clip_gradient_norm` | Encoge los gradientes si su norma pasa de 1,0 |
| 5 | `AdamW.__init__` / `step` | Mueve cada peso con sus dos medias y el decaimiento |
| 6 | `AdamW.zero_grad` | Borra los gradientes antes del paso siguiente |
| — | `AdamW.state_dict` / `load_state_dict` | Guardar y recuperar el historial (lo usará el checkpoint en el PR 6) |
| 6-7 | `cosine_learning_rate` | Tamaño del paso: calentamiento + coseno |

## La salida real

```bash
uv run python scripts/fabrica_optimizacion.py
```

```text
MODELO pequeño: d_model=16, 2 bloques, 326.736 parámetros (al azar)
FRASE: 'Once upon a time, there was a little cat.' → 11 tokens → 10 predicciones

━━ Estación 1 · model(...) + softmax: ¿cuánto % le da a la palabra correcta?
   tras «Once» → la correcta «upon» recibe 0.0108 %
   tras «upon» → la correcta «a» recibe 0.0095 %
   tras «a» → la correcta «time» recibe 0.0096 %
   tras «time» → la correcta «,» recibe 0.0101 %
   tras «,» → la correcta «there» recibe 0.0096 %
   tras «there» → la correcta «was» recibe 0.0103 %
   tras «was» → la correcta «a» recibe 0.0099 %
   tras «a» → la correcta «little» recibe 0.0100 %
   tras «little» → la correcta «cat» recibe 0.0095 %
   tras «cat» → la correcta «.» recibe 0.0091 %

━━ Estación 2 · cross_entropy: la pérdida = media de −log(probabilidad correcta)
   −log(0.00010809) = 9.1325   («upon»)
   −log(0.00009453) = 9.2666   («a»)
   −log(0.00009609) = 9.2502   («time»)
   … media de las 10 = 9.2269 · cross_entropy da 9.2269 · al azar sería ln(10000) = 9.2103

━━ Estación 3 · loss.backward(): un gradiente para cada uno de los pesos
   peso [fila «upon», columna 0] de la capa de salida: gradiente = -0.044760
   comprobación: lo empujo +0.001 → la pérdida cambia -0.00004482 (el gradiente preveía -0.00004476)
   gradientes de la fila de «upon» (correcta): [-0.04476, 0.016315, -0.062215, 0.175054, -0.013363, 0.132603]
   gradientes de la fila de «dog» (incorrecta):  [-1.4e-05, -8.2e-05, -2.6e-05, -7.8e-05, -6.1e-05, -0.000117]

━━ Estación 4 · clip_gradient_norm(…, 1.0)
   norma de todos los gradientes: 1.3519 → 1.0000

━━ Estación 5 · AdamW.step(): el mismo peso
   peso +0.004106 · gradiente (recortado) -0.03311026 · learning rate 0.0010
   media del gradiente -0.00331103 · media del cuadrado 0.0000548100
   peso después +0.005106  (cambio +0.001000)
   pérdida: 9.2269 → 9.2004 tras un solo paso

━━ Estación 6 · repetir 150 pasos (memorizar la frase)
   paso   0 · learning rate 0.0000 · pérdida 9.2269
   paso   1 · learning rate 0.0010 · pérdida 9.2004
   paso  10 · learning rate 0.0100 · pérdida 8.0096
   paso  25 · learning rate 0.0097 · pérdida 3.1807
   paso  50 · learning rate 0.0083 · pérdida 0.2630
   paso  75 · learning rate 0.0060 · pérdida 0.0276
   paso 100 · learning rate 0.0035 · pérdida 0.0126
   paso 125 · learning rate 0.0017 · pérdida 0.0091
   paso 150 · learning rate 0.0010 · pérdida 0.0074
   después de memorizar:
   tras «Once» → «upon»: 0.0108 % → 99.19 %
   tras «upon» → «a»: 0.0095 % → 99.46 %
   tras «a» → «time»: 0.0096 % → 99.06 %
   tras «time» → «,»: 0.0101 % → 99.16 %
   tras «,» → «there»: 0.0096 % → 99.31 %
   tras «there» → «was»: 0.0103 % → 99.26 %
   tras «was» → «a»: 0.0099 % → 99.46 %
   tras «a» → «little»: 0.0100 % → 99.07 %
   tras «little» → «cat»: 0.0095 % → 99.35 %
   tras «cat» → «.»: 0.0091 % → 99.40 %

━━ Estación 7 · cosine_learning_rate con los ajustes reales (warmup 100, total 800)
   paso   0 → 0.000000
   paso  50 → 0.000500
   paso 100 → 0.001000
   paso 200 → 0.000955
   paso 450 → 0.000550
   paso 700 → 0.000145
   paso 800 → 0.000100

PRODUCTO: pérdida 9.2269 → 0.0073; el modelo se sabe la frase de memoria.
```

## Qué mirar

- **Estación 2:** la pérdida inicial (9,2269) es casi la de adivinar al azar (ln 10.000 = 9,2103).
- **Estación 3:** el gradiente **acierta**: empujar el peso +0,001 cambia la pérdida −0,0000448, justo lo que predecía. La fila de la palabra correcta recibe gradientes grandes y la de «dog», casi cero.
- **Estación 5:** en el primer paso, AdamW mueve el peso casi exactamente el learning rate (+0,001), en la dirección que pedía el gradiente.
- **Estación 6:** «a» aparece dos veces con siguientes distintas («time» y «little»), y el modelo acierta las dos gracias a la atención.

---

# Parte 2 — El código

## `cross_entropy` · [L6](../../src/llm/training/loss.py#L6)

```python
    largest = flat_logits.max(dim=-1, keepdim=True).values
    log_sum_exp = largest.squeeze(-1) + torch.log(torch.exp(flat_logits - largest).sum(dim=-1))
    correct_logit = flat_logits.gather(dim=-1, index=flat_targets.unsqueeze(-1)).squeeze(-1)
    return (log_sum_exp - correct_logit).mean()
```

- `−log(softmax)` se puede escribir sin calcular el softmax: `log(Σ e^todas) − puntuación_correcta`.
- `log(Σ e^todas)` (*logsumexp*) se calcula restando antes la mayor, el mismo truco que en el softmax del PR #19: con puntuaciones de 10.000 no se desborda.
- `gather` saca, en cada posición, la puntuación de la palabra correcta.

## `AdamW.step` · [L37](../../src/llm/training/optimizer.py#L37)

```python
            parameter.mul_(1 - self.learning_rate * self.weight_decay)              # encoger (la W)
            first.mul_(beta1).add_(gradient, alpha=1 - beta1)                        # media «hacia dónde»
            second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)         # media «cuánto» (cuadrado)
            denominator = (second.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
            parameter.addcdiv_(first, denominator, value=-step_size)                # paso
```

- **`first`**: media del gradiente, que da **inercia**. Con β₁ = 0,9, cada paso guarda el 90 % de la dirección anterior.
- **`second`**: media del gradiente al cuadrado, que mide **cuánto se mueve** típicamente ese peso.
- **El paso** es `first / √second`: los pesos con gradientes grandes y ruidosos dan pasos prudentes, y los de gradientes pequeños pero constantes, pasos más largos.
- **`bias_correction`**: las medias empiezan en 0 y al principio salen demasiado pequeñas; estos factores lo compensan. Por eso el primer paso mueve casi exactamente el learning rate.
- El orden de las operaciones es el mismo que en `torch.optim.AdamW`, y un test comprueba que tras 10 pasos los pesos coinciden.

## `cosine_learning_rate` · [L77](../../src/llm/training/optimizer.py#L77)

```python
    if step < warmup_steps:
        return max_learning_rate * step / warmup_steps                     # subida en línea recta
    if step >= total_steps:
        return min_learning_rate
    progress = (step - warmup_steps) / (total_steps - warmup_steps)          # de 0 a 1
    return min_learning_rate + 0.5 * (1 + math.cos(math.pi * progress)) * (max_learning_rate - min_learning_rate)
```

`cos(π·progreso)` va de 1 a −1, así que `0,5·(1 + cos)` va de 1 a 0: una bajada suave desde el máximo hasta el mínimo.

## `clip_gradient_norm` · [L89](../../src/llm/training/optimizer.py#L89)

```python
    total_norm = math.sqrt(sum(gradient.pow(2).sum().item() for gradient in gradients))
    scale = max_norm / (total_norm + 1e-6)
    if scale < 1:
        for gradient in gradients:
            gradient.mul_(scale)
```

La norma trata **todos** los gradientes como un único vector gigante. Si pasa del límite, todos se multiplican por el mismo factor: la **dirección** del paso se conserva y solo se reduce su tamaño.
