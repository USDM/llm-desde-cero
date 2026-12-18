# Recorrido — TK-transformer-7: el modelo continúa «Once upon a time»

> 🎬 **Explicación visual principal**: [`docs/visual/generar.html`](../visual/generar.html) (con control interactivo de temperatura).
> Se regenera con `uv run python scripts/visual_generar.py [carpeta_del_entrenamiento]`.
>
> Código: [`model/generation.py`](../../src/llm/model/generation.py) · [`generate.py`](../../src/llm/generate.py) · Issue #17 · Ficha: [Generar texto](../sistema/casos-de-uso/generar-texto.md)

---

# Parte 1 — La fábrica (referencia)

## El mapa: las funciones del PR

| Función | Qué hace |
|---|---|
| `choose_next_token` | Puntuaciones → ÷ temperatura → softmax → acumulado → número al azar → token (o el más probable si T = 0) |
| `generate` | Ventana de contexto, elegir, añadir, repetir; para en `<|endoftext|>` |
| `find_checkpoint` · `load_trained_model` | Cargar el último checkpoint (o el de `--step`) con su configuración y tokenizador |
| `run_generate` · comando `llm.generate` | Todo junto desde la terminal |

## La salida real

```bash
uv run python scripts/fabrica_generar.py
```

```text
COMIENZO: 'Once upon a time' → [427, 437, 259, 396] · modelo del paso 702 · temperatura 0.8

━━ Palabra 1 · contexto «…Once ␣upon ␣a ␣time»
   ','          puntuación +11.453 → ÷0.8 → softmax →  98.9 %
   '.'          puntuación +6.929 → ÷0.8 → softmax →   0.3 %
   '␣there'     puntuación +6.194 → ÷0.8 → softmax →   0.1 %
   '!'          puntuación +6.111 → ÷0.8 → softmax →   0.1 %
   '␣and'       puntuación +5.360 → ÷0.8 → softmax →   0.0 %
   '␣he'        puntuación +5.213 → ÷0.8 → softmax →   0.0 %
   número al azar 0.4963 → cae en el tramo [0.0013, 0.9904) de ',' (98.9 %) → se añade

━━ Palabra 2 · contexto «…Once ␣upon ␣a ␣time ,»
   '␣there'     puntuación +11.202 → ÷0.8 → softmax →  96.2 %
   '␣in'        puntuación +8.496 → ÷0.8 → softmax →   3.3 %
   '␣a'         puntuación +6.246 → ÷0.8 → softmax →   0.2 %
   '␣with'      puntuación +5.016 → ÷0.8 → softmax →   0.0 %
   '␣the'       puntuación +4.974 → ÷0.8 → softmax →   0.0 %
   '␣and'       puntuación +4.318 → ÷0.8 → softmax →   0.0 %
   número al azar 0.7682 → cae en el tramo [0.0364, 0.9982) de '␣there' (96.2 %) → se añade

━━ Palabra 3 · contexto «…Once ␣upon ␣a ␣time , ␣there»
   '␣was'       puntuación +11.839 → ÷0.8 → softmax →  93.0 %
   '␣lived'     puntuación +9.668 → ÷0.8 → softmax →   6.2 %
   '␣were'      puntuación +7.350 → ÷0.8 → softmax →   0.3 %
   '␣loved'     puntuación +6.220 → ÷0.8 → softmax →   0.1 %
   '␣had'       puntuación +6.079 → ÷0.8 → softmax →   0.1 %
   '␣would'     puntuación +5.912 → ÷0.8 → softmax →   0.1 %
   número al azar 0.0885 → cae en el tramo [0.0005, 0.9303) de '␣was' (93.0 %) → se añade

━━ Palabra 4 · contexto «…␣upon ␣a ␣time , ␣there ␣was»
   '␣a'         puntuación +12.373 → ÷0.8 → softmax →  99.3 %
   '␣an'        puntuación +7.959 → ÷0.8 → softmax →   0.4 %
   '␣many'      puntuación +6.739 → ÷0.8 → softmax →   0.1 %
   '␣the'       puntuación +6.132 → ÷0.8 → softmax →   0.0 %
   '␣something' puntuación +5.448 → ÷0.8 → softmax →   0.0 %
   '␣two'       puntuación +5.038 → ÷0.8 → softmax →   0.0 %
   número al azar 0.1320 → cae en el tramo [0.0000, 0.9934) de '␣a' (99.3 %) → se añade

━━ Palabra 5 · contexto «…␣a ␣time , ␣there ␣was ␣a»
   '␣little'    puntuación +8.917 → ÷0.8 → softmax →  58.3 %
   '␣big'       puntuación +7.781 → ÷0.8 → softmax →  14.1 %
   '␣small'     puntuación +7.051 → ÷0.8 → softmax →   5.7 %
   '␣boy'       puntuación +6.337 → ÷0.8 → softmax →   2.3 %
   '␣girl'      puntuación +5.792 → ÷0.8 → softmax →   1.2 %
   '␣kind'      puntuación +5.647 → ÷0.8 → softmax →   1.0 %
   número al azar 0.3074 → cae en el tramo [0.1496, 0.7329) de '␣little' (58.3 %) → se añade

━━ Palabra 6 · contexto «…␣time , ␣there ␣was ␣a ␣little»
   '␣girl'      puntuación +9.180 → ÷0.8 → softmax →  57.9 %
   '␣boy'       puntuación +8.654 → ÷0.8 → softmax →  30.0 %
   '␣bird'      puntuación +6.737 → ÷0.8 → softmax →   2.7 %
   '␣cat'       puntuación +6.060 → ÷0.8 → softmax →   1.2 %
   '␣dog'       puntuación +6.037 → ÷0.8 → softmax →   1.1 %
   '␣mouse'     puntuación +5.807 → ÷0.8 → softmax →   0.9 %
   número al azar 0.6341 → cae en el tramo [0.0569, 0.6356) de '␣girl' (57.9 %) → se añade

━━ Palabra 7 · contexto «…, ␣there ␣was ␣a ␣little ␣girl»
   '␣named'     puntuación +12.149 → ÷0.8 → softmax →  96.7 %
   '␣who'       puntuación +8.998 → ÷0.8 → softmax →   1.9 %
   '␣called'    puntuación +8.388 → ÷0.8 → softmax →   0.9 %
   '.'          puntuación +7.728 → ÷0.8 → softmax →   0.4 %
   '␣came'      puntuación +5.672 → ÷0.8 → softmax →   0.0 %
   '␣and'       puntuación +5.590 → ÷0.8 → softmax →   0.0 %
   número al azar 0.4901 → cae en el tramo [0.0048, 0.9716) de '␣named' (96.7 %) → se añade

━━ Palabra 8 · contexto «…␣there ␣was ␣a ␣little ␣girl ␣named»
   '␣Lily'      puntuación +8.546 → ÷0.8 → softmax →  26.4 %
   '␣Tim'       puntuación +8.081 → ÷0.8 → softmax →  14.7 %
   '␣Tom'       puntuación +8.041 → ÷0.8 → softmax →  14.0 %
   '␣Sue'       puntuación +7.396 → ÷0.8 → softmax →   6.3 %
   '␣Lucy'      puntuación +7.277 → ÷0.8 → softmax →   5.4 %
   '␣Max'       puntuación +7.213 → ÷0.8 → softmax →   5.0 %
   número al azar 0.8964 → cae en el tramo [0.8625, 0.9021) de '␣Amy' (4.0 %) → se añade

━━ El cuento entero (misma semilla)
   [sin_entrenar] 'Once upon a time wreck plot doorco crawl cuddle port thieves starts vines knotaches� pig Trhousendyonse roundalk respons Printy knock causinghero scru customersall Jenushed bubblesNate mud pumpation Heungarley rather bandages Sunday sheep Annieked O caterpillar budge brightestado easily Ralph servantsndymare mushyung windy squirrel set pin characBabyerry Uncle Mamma blueberryhouse examined scurryingeat pondinary Ziggy SamanthaBrad shoo restoredist costumes push I pedaling More\x0bRo zoomedxygen yog impossible rocket prayer robin whimpered Brian3Fin tops bloomed painens'
   [entrenado] 'Once upon a time, there was a little girl named Amy. Lily loved to play with her friends in the park. One day, Lucy saw a picture in the park. It was a big, red apple in the ground. She was very happy and thanked the boy for saving his friends.\nAs he saw a little boy named Tim had a lot of picture for a new friend. Tom thought it was a toy, running around, and he had a great day. Tim felt sad, so he knew he had'
   [temperatura_0] 'Once upon a time, there was a little girl named Lily. She loved to play with her friends. One day, she saw a big, red ball. She was very happy. She wanted to play with her friends.\nTim\'s mom saw her mom and said, "I\'m sorry, Lily. I will help you find it." Lily was happy and said, "I can\'t find you. I will'
   [temperatura_1_5] 'Once upon a time, dirt. He loved two words uncomfortable cars any stone because the stick could seen confused costume said to Jim exercise again feet\'s gun praised, she told them cell her good friends, Lily player design passedrow many knowing: Lily\'s toilet pony stopped whichShh swayed sayinguel Ex," told her they found'
```

## Qué mirar

- **Palabras 1 a 4:** el modelo está muy seguro («,» 98,9 %, «there» 96,2 %, «was» 93,0 %, «a» 99,3 %): la apertura típica de TinyStories.
- **Palabra 5:** duda más («little» 58,3 %). Ahí es donde la temperatura y el azar deciden.
- **Antes y después:** con la misma semilla, el paso 0 escribe palabras sueltas y el paso 702 escribe un cuento.
- **Temperatura 0:** el texto más coherente, pero repetitivo («She was very happy. She wanted to play with her friends.»). **Temperatura 1,5:** demasiado azar.

---

# Parte 2 — El código

## `choose_next_token` · [`model/generation.py`](../../src/llm/model/generation.py)

```python
    if temperature == 0:
        return int(logits.argmax())
    probabilities = softmax(logits / temperature, dim=-1)
    cumulative = probabilities.cumsum(dim=-1)
    random_point = torch.rand(1, generator=generator)
    chosen = int(torch.searchsorted(cumulative, random_point))
```

- **Temperatura 0:** `argmax`, la más probable. Sin azar.
- **`cumsum`**: la «regla» de 0 a 1. El tramo de cada palabra es tan ancho como su porcentaje.
- **`searchsorted`**: busca el primer punto de la regla que supera el número al azar. Esa es la palabra elegida.
- El muestreo está escrito a mano (acumulado + número al azar) en vez de usar `torch.multinomial`, para que se vea cómo funciona.

## `generate`

```python
    for _ in range(max_new_tokens):
        context = sequence[-model.context_length:]
        logits = model(torch.tensor([context]))[0, -1]
        next_token = choose_next_token(logits, temperature, generator)
        new_tokens.append(next_token)
        sequence.append(next_token)
        if next_token == end_of_text_id:
            break
```

En cada vuelta, **todo el texto** vuelve a pasar por el modelo (hasta 128 tokens), aunque solo se use la última posición. Es la forma sencilla y lenta; la fase 4 la acelerará guardando los cálculos de las palabras anteriores (**KV cache**).
