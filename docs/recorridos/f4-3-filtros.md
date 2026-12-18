# Recorrido — TK-inferencia-3: top-k y top-p

> 🎬 **Explicación visual principal**: [`docs/visual/filtros.html`](../visual/filtros.html) (se regenera con `uv run python scripts/visual_filtros.py`).
>
> Código: [`model/generation.py`](../../src/llm/model/generation.py) (`filter_logits`, `choose_next_token`) · [`generate.py`](../../src/llm/generate.py) (`--top-k`, `--top-p`) · Issue #29 · Ficha: [Generar texto](../sistema/casos-de-uso/generar-texto.md)

**En una frase.** Antes de lanzar el azar se quitan las palabras improbables: con **top-k** quedan
las k mejores (siempre el mismo número) y con **top-p** las mejores hasta sumar p (pocas si el modelo
está seguro, muchas si duda); a las quitadas se les pone 0 %, las que quedan se reparten el 100 %, y
la temperatura se aplica antes.

## La salida real

```bash
uv run python scripts/fabrica_filtros.py
```

```text
━━ Un paso: tras «Once upon a time, there was a little» (temperatura 1.0)
   palabra          antes  acumulado    top-k 5  top-p 0.9
   ␣girl           42.63%      42.6%     56.66%     47.36%
   ␣boy            25.19%      67.8%     33.48%     27.98%
   ␣bird            3.70%      71.5%      4.92%      4.11%
   ␣cat             1.88%      73.4%      2.50%      2.09%
   ␣dog             1.84%      75.2%      2.44%      2.04%
   ␣mouse           1.46%      76.7%      0.00%      1.62%
   ␣fish            0.85%      77.6%      0.00%      0.94%
   ␣little          0.81%      78.4%      0.00%      0.90%
   ␣bug             0.64%      79.0%      0.00%      0.71%
   ␣bunny           0.63%      79.6%      0.00%      0.70%
   ␣frog            0.55%      80.2%      0.00%      0.61%
   ␣rabbit          0.53%      80.7%      0.00%      0.59%
   ␣old             0.52%      81.2%      0.00%      0.58%
   ␣red             0.46%      81.7%      0.00%      0.51%
   ␣man             0.45%      82.1%      0.00%      0.50%
   quedan: top-k → 5 palabras · top-p → 131 palabras (de 10.000)

━━ Vuelta a vuelta (top-p 0.9): cuántas palabras quedan en el núcleo
   vuelta  1 · tras '␣time'      · la favorita ',' tiene  94.7% → núcleo de    1 palabras → elige ','
   vuelta  2 · tras ','          · la favorita '␣there' tiene  90.1% → núcleo de    1 palabras → elige '␣there'
   vuelta  3 · tras '␣there'     · la favorita '␣was' tiene  86.1% → núcleo de    2 palabras → elige '␣was'
   vuelta  4 · tras '␣was'       · la favorita '␣a' tiene  97.0% → núcleo de    1 palabras → elige '␣a'
   vuelta  5 · tras '␣a'         · la favorita '␣little' tiene  34.4% → núcleo de  345 palabras → elige '␣little'
   vuelta  6 · tras '␣little'    · la favorita '␣girl' tiene  42.6% → núcleo de  131 palabras → elige '␣boy'
   vuelta  7 · tras '␣boy'       · la favorita '␣named' tiene  95.1% → núcleo de    1 palabras → elige '␣named'
   vuelta  8 · tras '␣named'     · la favorita '␣Tim' tiene  67.0% → núcleo de   11 palabras → elige '␣Max'
   vuelta  9 · tras '␣Max'       · la favorita '.' tiene  96.8% → núcleo de    1 palabras → elige '.'
   vuelta 10 · tras '.'          · la favorita '␣Tim' tiene  41.4% → núcleo de   17 palabras → elige '␣Tim'
   vuelta 11 · tras '␣Tim'       · la favorita '␣loved' tiene  39.4% → núcleo de    6 palabras → elige '␣had'
   vuelta 12 · tras '␣had'       · la favorita '␣a' tiene  83.2% → núcleo de    3 palabras → elige '␣a'
   vuelta 13 · tras '␣a'         · la favorita '␣big' tiene  18.5% → núcleo de  620 palabras → elige '␣big'
   vuelta 14 · tras '␣big'       · la favorita ',' tiene  18.5% → núcleo de 1392 palabras → elige ','
   vuelta 15 · tras ','          · la favorita '␣red' tiene  14.6% → núcleo de  907 palabras → elige '␣red'
   vuelta 16 · tras '␣red'       · la favorita '␣ball' tiene  44.2% → núcleo de  676 palabras → elige '␣ball'
   vuelta 17 · tras '␣ball'      · la favorita '.' tiene  48.3% → núcleo de   12 palabras → elige '␣in'
   vuelta 18 · tras '␣in'        · la favorita '␣the' tiene  63.5% → núcleo de    4 palabras → elige '␣her'
   vuelta 19 · tras '␣her'       · la favorita '␣room' tiene  25.4% → núcleo de  662 palabras → elige '␣toys'
   vuelta 20 · tras '␣toys'      · la favorita '.' tiene  85.0% → núcleo de    2 palabras → elige '.'
   vuelta 21 · tras '.'          · la favorita '␣One' tiene  20.9% → núcleo de   19 palabras → elige '␣It'
   vuelta 22 · tras '␣It'        · la favorita '␣was' tiene  68.6% → núcleo de    5 palabras → elige '␣liked'
   vuelta 23 · tras '␣liked'     · la favorita '␣to' tiene  93.3% → núcleo de    1 palabras → elige '␣to'
   vuelta 24 · tras '␣to'        · la favorita '␣play' tiene  40.5% → núcleo de  258 palabras → elige '␣buy'
   vuelta 25 · tras '␣buy'       · la favorita '␣a' tiene   9.3% → núcleo de  497 palabras → elige '?"'
   vuelta 26 · tras '?"'         · la favorita '⏎' tiene  25.1% → núcleo de   75 palabras → elige '␣Tim'
   vuelta 27 · tras '␣Tim'       · la favorita '␣asked' tiene  17.5% → núcleo de   39 palabras → elige '␣decided'
   vuelta 28 · tras '␣decided'   · la favorita '␣to' tiene  93.0% → núcleo de    1 palabras → elige '␣to'
   vuelta 29 · tras '␣to'        · la favorita '␣play' tiene  14.3% → núcleo de  195 palabras → elige '␣be'
   vuelta 30 · tras '␣be'        · la favorita '␣a' tiene  17.6% → núcleo de  248 palabras → elige '␣in'

━━ Cuentos (misma semilla)
   [temperatura 1,5] 'Once upon a time, dirt. He loved two words uncomfortable cars any stone because the stick could seen confused costume said to Jim exercise again feet\'s gun praised, she told them cell her good friends, Lily player design passedrow many knowing: Lily\'s toilet pony stopped whichShh swayed sayinguel Ex," told her they found'
   [temperatura 1,5 · top-k 40] 'Once upon a time, there was a little boy named Amy. Sue wanted to play and go there were best friend, found some home!" He felt nervous, in the sun from the park.\nOne sunny day, Sue was playing. He saw Ben would make big party fall together. Bob was sad, happy.'
   [temperatura 1,5 · top-p 0,9] 'Once upon a time, friendly!" The moral light thought thanked things will take your of hand." Lily hid poked the stuck From healthy remembered louder toy seen hallway.\nThe bag melted went up the toy is planes clean after high for shelf, his hand rat angel?" when heart welcoming How Sammy beg things look a kindYes'
   [temperatura 1,0 · top-p 0,9] 'Once upon a time, there was a little boy named Max. Tim had a big, red ball in her toys. It liked to buy?" Tim decided to be in the pool.\nOne day, Sally went on a new hole. They saw the huge box and made everything around the music. Tim was happy to'
   [temperatura 1,0 · top-k 40 · top-p 0,9] 'Once upon a time, there was a little girl named Amy. Tom had a big, red ball in the park. One day, Mia saw a small, little girl named Amy. She was a big boat in the sky. Lily and her mom looked like a toy car and found the cake. She was not happy'
```

## Qué mirar

- **Un paso:** con top-k 5 «girl» sube de 42,6 % a 56,7 %; con top-p 0,9 quedan **131** palabras.
- **Vuelta a vuelta:** el núcleo de top-p va de **1** palabra (tras «Once upon a time» solo cabe «,»)
  a **1.392** (tras «a big»). top-k dejaría siempre 40.
- **Cuentos:** a temperatura 1,5, top-k 40 arregla mucho; top-p 0,9 no tanto, porque la temperatura
  alta iguala los porcentajes **antes** del filtro y el 90 % se llena de palabras.

---

# Parte 2 — El código

## `filter_logits`

```python
    if top_k is not None and top_k < len(filtered):
        kth_best = filtered.topk(top_k).values[-1]          # la puntuación de la k-ésima
        filtered[filtered < kth_best] = float("-inf")
    if top_p is not None and top_p < 1:
        probabilities = softmax(filtered, dim=-1)
        sorted_probabilities, order = probabilities.sort(descending=True)
        sum_before = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
        remove_sorted = sum_before >= top_p                  # sus anteriores ya llegan a p → sobra
        filtered[order[remove_sorted]] = float("-inf")
```

- **top-k:** todo lo que está por debajo de la k-ésima puntuación, a −∞.
- **top-p:** «lo que suman las que van antes» de cada palabra; si eso ya llega a p, la palabra sobra.
  Así la primera nunca se quita (antes de ella no hay nada: suma 0).
- −∞ se convierte en 0 % en softmax (`e^−∞ = 0`), y el 100 % se reparte entre las que quedan.

## `choose_next_token`

```python
    if temperature == 0:
        return int(logits.argmax())
    scaled = logits / temperature
    if top_k is not None or top_p is not None:
        scaled = filter_logits(scaled, top_k, top_p)
    probabilities = softmax(scaled, dim=-1)
    …   # acumulado + número al azar, como en el PR #24
```

El orden es temperatura → top-k → top-p → softmax → azar.
