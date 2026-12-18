# Recorrido — TK-inferencia-4: perplejidad y examen

> 🎬 **Explicación visual principal**: [`docs/visual/evaluar.html`](../visual/evaluar.html) (se regenera con `uv run python scripts/visual_evaluar.py`).
>
> Código: [`evaluation.py`](../../src/llm/evaluation.py) (`perplexity`, `whole_word_ids`, `build_cloze_exam`, `score_cloze_exam`) · [`evaluate.py`](../../src/llm/evaluate.py) (comando `python -m llm.evaluate`) · Issue #30 · Ficha: [Evaluar el modelo](../sistema/casos-de-uso/evaluar-modelo.md)

**En una frase.** Se toman textos que el modelo nunca vio (validación) y se mide de dos formas: la
**perplejidad** (= e^pérdida media, «entre cuántas palabras duda»: de 10.100,8 recién nacido a 23,6
al final) y un **examen** de 100 palabras tapadas, mirando si acierta a la primera (top-1) o entre sus
5 favoritas (top-5); siempre las mismas ventanas y las mismas preguntas, para poder comparar checkpoints.

## La salida real

```bash
uv run python -m llm.evaluate --run runs/tiny     # la tabla (y evaluation.json)
uv run python scripts/fabrica_evaluar.py           # la fábrica, paso a paso
```

```text
━━ Perplejidad (modelo del paso 702): pérdida de cada ventana de 128 tokens de validación
   ventana 0 (tokens 0–128) «
Once upon a time, there was a little boy named Ti…» pérdida paso 0 = 9.216 · paso 702 = 2.208
   ventana 1 (tokens 128–256) «. Can you show me where they are?"
Tim knew where …» pérdida paso 0 = 9.206 · paso 702 = 2.686
   ventana 2 (tokens 256–384) « leaf on the ground. He thought it looked like a f…» pérdida paso 0 = 9.222 · paso 702 = 3.395
   ventana 3 (tokens 384–512) «, and their fun day. Tim and Spot were very happy,…» pérdida paso 0 = 9.206 · paso 702 = 2.555
   ventana 4 (tokens 512–640) « and waited.
One morning, Sue ran to the garden an…» pérdida paso 0 = 9.247 · paso 702 = 2.800
   ventana 5 (tokens 640–768) « ladder, but it was too big. The ball was sad.
The…» pérdida paso 0 = 9.214 · paso 702 = 2.066
   dentro de la ventana 0, posición a posición (modelo del último paso):
      tras        '⏎' la correcta era     'Once': p = 0.0419 → −ln p = 3.172
      tras     'Once' la correcta era    ' upon': p = 0.9261 → −ln p = 0.077
      tras    ' upon' la correcta era       ' a': p = 0.9926 → −ln p = 0.007
      tras       ' a' la correcta era    ' time': p = 0.9931 → −ln p = 0.007
      tras    ' time' la correcta era        ',': p = 0.9857 → −ln p = 0.014
      tras        ',' la correcta era   ' there': p = 0.8663 → −ln p = 0.143
      tras   ' there' la correcta era     ' was': p = 0.8953 → −ln p = 0.111
      tras     ' was' la correcta era       ' a': p = 0.9778 → −ln p = 0.022
      tras       ' a' la correcta era  ' little': p = 0.3347 → −ln p = 1.095
      tras  ' little' la correcta era     ' boy': p = 0.2748 → −ln p = 1.292
      … media de las 128 posiciones = 2.208 (la pérdida de la ventana 0)
   … media de las 512 ventanas = 3.1591 → perplejidad = e^3.1591 = 23.55

━━ Examen (100 preguntas): las primeras 8
   «…wan, Dad?" Ben asks.
Mom and Dad look at the swan and smile.» ___ → respuesta: ' They'
      paso 0:   apons,  safe,  rep, io,  pasta → fallo
      paso 702:  They 43%,  She 14%,  " 10%, ⏎ 6%,  He 5% → top-1
   «… let's look for a picture together." They looked and looked,» ___ → respuesta: ' but'
      paso 0:    Birdy,  camera, aisy,  board,  sear → fallo
      paso 702:  but 36%,  and 15%,  so 5%,  happy 3%,  " 2% → top-1
   «… and thread to mend the net. She carefully stitched the hole» ___ → respuesta: ' until'
      paso 0:    designed, ecause, Jim,  mater, Keep → fallo
      paso 702:  and 45%, , 8%,  in 7%,  to 3%,  with 3% → fallo
   «…ght it would be fun to play with. He pushed the skull into a» ___ → respuesta: ' puddle'
      paso 0:    test, Momo,  En,  zooming, ordinary → fallo
      paso 702:  big 36%,  tree 7%,  small 4%,  new 1%,  little 1% → fallo
   «…saw her friends and they cheered for her.
Mia ran faster and» ___ → respuesta: ' faster'
      paso 0:   ime,  Rocco,  Rae,  farm, body → fallo
      paso 702:  said 17%,  saw 5%,  started 3%,  ran 3%,  went 3% → fallo
   «… noise outside. They went out to see what it was. They saw a» ___ → respuesta: ' big'
      paso 0:    relaxing,  braver,  smelled,  zooming, vroom → fallo
      paso 702:  big 46%,  little 6%,  small 4%,  bird 1%,  tree 1% → top-1
   «…iends. And whenever they finished playing, they would always» ___ → respuesta: ' share'
      paso 0:    tanks,  driving,  stopped,  shell,  familiar → fallo
      paso 702:  be 12%,  have 6%,  play 4%,  make 4%,  see 4% → fallo
   «…he saw an ugly game. It had stripes on the cover and Bob was» ___ → respuesta: ' curious'
      paso 0:    sparkles,  x,  pu, uxury,  milk → fallo
      paso 702:  very 11%,  so 7%,  not 7%,  happy 6%,  a 4% → fallo

━━ La tabla de llm.evaluate
   paso    0 · pérdida 9.2204 · perplejidad   10100.8 · top-1 0% · top-5 0% · 9.1 s
   paso  200 · pérdida 3.9110 · perplejidad      50.0 · top-1 16% · top-5 29% · 7.1 s
   paso  400 · pérdida 3.3782 · perplejidad      29.3 · top-1 22% · top-5 43% · 8.2 s
   paso  600 · pérdida 3.2024 · perplejidad      24.6 · top-1 26% · top-5 42% · 11.8 s
   paso  702 · pérdida 3.1591 · perplejidad      23.6 · top-1 28% · top-5 45% · 8.6 s
```

## Qué mirar

- **Paso 0 ≈ vocabulario:** perplejidad 10.100,8 con 10.000 palabras. Con pesos al azar reparte casi
  igual: −ln(1/10.000) = 9,21, y su pérdida es 9,22. Buena comprobación de que las cuentas están bien.
- **Posición a posición:** «Once upon a time» casi 0 de pérdida; el comienzo del cuento y el nombre,
  mucha. La media de las 128 da exactamente la pérdida de la ventana 0 (2,208).
- **Los fallos son razonables:** «big» en vez de «puddle», «said» en vez de «faster».
- **Ruido:** top-5 baja de 43 % a 42 % entre los pasos 400 y 600, pero es 1 pregunta de 100; la
  perplejidad (65.536 predicciones) sí sigue bajando.

---

# Parte 2 — El código

## `perplexity`

```python
    available_windows = (len(tokens) - 1) // context_length  # cada ventana necesita 1 token más
    windows = min(number_of_windows, available_windows)
    for first_window in range(0, windows, batch_size):
        starts = np.arange(first_window, min(first_window + batch_size, windows)) * context_length
        chunks = torch.from_numpy(tokens[starts[:, None] + np.arange(context_length + 1)].astype(np.int64))
        inputs, targets = chunks[:, :-1], chunks[:, 1:]
        predictions = targets.numel()
        total_loss += cross_entropy(model(inputs), targets).item() * predictions
        total_predictions += predictions
    mean_loss = total_loss / total_predictions
    return mean_loss, math.exp(mean_loss)
```

- Ventanas **sin solaparse** que empiezan en 0, 128, 256… Cada una lleva 129 tokens: 128 de entrada y,
  corridos uno, 128 objetivos (como `get_batch`, pero sin azar).
- `cross_entropy` devuelve la **media** del lote; se multiplica por cuántas predicciones tiene para
  sumar bien aunque un lote sea más corto.
- `@torch.no_grad()`: solo medimos, no hace falta guardar nada para aprender.

## `build_cloze_exam`

```python
    positions = np.nonzero(np.isin(tokens, whole_word_ids(tokenizer)))[0]
    positions = positions[positions >= context_tokens]
    end_of_text_so_far = np.concatenate([[0], np.cumsum(tokens == end_of_text_id)])
    same_story = end_of_text_so_far[positions] - end_of_text_so_far[positions - context_tokens] == 0
    positions = positions[same_story]
    chosen = np.sort(np.random.default_rng(seed).choice(positions, size=number_of_questions, replace=False))
```

- `whole_word_ids`: tokens que son «espacio + solo letras, 3 o más» (`␣big` sí; `,`, `␣a`, `ing` no).
- El truco del **contador acumulado**: `end_of_text_so_far[i]` = cuántos fines de cuento hay antes de
  `i`. Si es igual al principio y al final del contexto, no hay ninguno en medio → mismo cuento.
- Semilla fija → siempre las mismas 100 preguntas.

## `score_cloze_exam`

```python
    last_scores = model(contexts)[:, -1]               # (preguntas, vocab)
    best_five = last_scores.topk(5, dim=-1).indices    # (preguntas, 5)
    top1 = (best_five[:, 0] == answers).float().mean().item()
    top5 = (best_five == answers[:, None]).any(dim=-1).float().mean().item()
```

Las 100 preguntas en un solo lote. No hace falta softmax: el orden de las puntuaciones es el mismo que
el de los porcentajes.

## `python -m llm.evaluate`

Construye el examen **una vez** y pasa por cada checkpoint (`step_*.pt`): carga, perplejidad, examen,
segundos. Imprime la fila y al final guarda todo en `evaluation.json`. Sin `run.json` → `error: …` y
código de salida 1.
