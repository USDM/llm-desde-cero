# Recorrido — TK-transformer-6: entrenar con TinyStories en la CPU

> 🎬 **Explicación visual principal**: [`docs/visual/entrenamiento.html`](../visual/entrenamiento.html), con la curva real del entrenamiento.
> Se regenera con `uv run python scripts/visual_entrenamiento.py [carpeta_del_entrenamiento]`.
>
> Código: [`training/data.py`](../../src/llm/training/data.py) · [`training/checkpoint.py`](../../src/llm/training/checkpoint.py) · [`training/loop.py`](../../src/llm/training/loop.py) · [`train.py`](../../src/llm/train.py) · [`data.py`](../../src/llm/data.py) · Issue #16
> Fichas: [Preparar los datos](../sistema/casos-de-uso/preparar-datos.md) · [Entrenar el modelo](../sistema/casos-de-uso/entrenar-modelo.md) · [Checkpoints](../sistema/infraestructura/checkpoint.md)

---

# Parte 1 — La fábrica (referencia)

## El mapa: las funciones del PR

| Estación | Función | Qué hace |
|---|---|---|
| 1 | `split_into_stories` | Corta el texto después de cada `<|endoftext|>` |
| 1 | `prepare_token_files` · comando `llm.data prepare` | Codifica, aparta el 5 % final para validación, guarda `train.npy` y `val.npy` en uint16 |
| 2 | `load_tokens` | Abre un `.npy` sin cargarlo entero (memmap) |
| 3 | `get_batch` | Trozos al azar: entradas y objetivos desplazados una posición |
| 4 | `TrainingSettings` · `train_one_step` | Un paso: learning rate, lote, pérdida, gradientes, recorte, AdamW |
| 5 | `estimate_validation_loss` | Pérdida con 8 lotes fijos de validación |
| 6 | `save_checkpoint` · `read_checkpoint` · `load_checkpoint` | Guardar y retomar exactamente igual |
| 7 | `run_training` · comando `llm.train` | Todo junto: logs, validación, checkpoints, NaN, `--resume`, `--max-minutes` |

## La salida real

```bash
uv run python scripts/fabrica_entrenamiento_modelo.py
```

```text
━━ Estación 1 · split_into_stories + prepare_token_files (texto pequeño, para verlo entero)
   cuento: 'Once upon a time, there was a cat.<|endoftext|>'
   cuento: 'Lily had a red ball.<|endoftext|>'
   cuento: 'Tom ran fast.<|endoftext|>'
   → entrenamiento 18 tokens: Once ␣upon ␣a ␣time , ␣there ␣was ␣a ␣cat . <|endoftext|> Lily ␣had ␣a ␣red ␣ball . <|endoftext|>
   → validación 5 tokens: Tom ␣ran ␣fast . <|endoftext|>

━━ Estación 2 · load_tokens (TinyStories de verdad, sin cargarlo entero: memmap)
   train.npy: 5.189.519 tokens (uint16, 10.4 MB) · val.npy: 272.228 tokens
   primeros: 117=u 860=␣don 491='t 502=␣have 266=␣to 326=␣be 605=␣scared 371=␣of 262=␣the 908=␣loud 463=␣dog 44=,

━━ Estación 3 · get_batch(lote=2, contexto=8)
   fila 0 entradas : ␣to | ␣try | ␣them | ␣on | ␣and | ␣pretend | ␣to | ␣be
   fila 0 objetivos: ␣try | ␣them | ␣on | ␣and | ␣pretend | ␣to | ␣be | ␣different   (las mismas, desplazadas una)
   fila 1 entradas : ␣said | , | ␣" | I | ␣will | ␣introduce | ␣you | ␣to
   fila 1 objetivos: , | ␣" | I | ␣will | ␣introduce | ␣you | ␣to | ␣your   (las mismas, desplazadas una)

━━ Estación 4 · train_one_step (modelo real, 3,4 M parámetros)
   lote 32 × contexto 128 = 4096 tokens por paso
   paso 0: lr 0.0 → pérdida 9.2186 · paso 1: lr 1e-05 → pérdida 9.2173

━━ Estación 5 · estimate_validation_loss (siempre los mismos lotes de cuentos no vistos)
   antes de entrenar: 9.2196  (≈ ln 10000 = 9,21)

━━ Estación 6 · save_checkpoint / load_checkpoint
   guarda: ['model', 'optimizer', 'step', 'generator', 'config'] · 41.0 MB · al cargar: paso 2, ¿pesos idénticos? True

━━ Estación 7 · el entrenamiento real (runs/tiny/metrics.jsonl)
   paso    0 · validación 9.2185
   paso  100 · pérdida 5.3310 · validación 5.2476 · 2981 tokens/s · 235.0 s
   paso  200 · pérdida 3.7919 · validación 3.8627 · 3385 tokens/s · 359.7 s
   paso  300 · pérdida 3.6585 · validación 3.5129 · 4805 tokens/s · 464.5 s
   paso  400 · pérdida 3.3048 · validación 3.3262 · 5194 tokens/s · 568.4 s
   paso  500 · pérdida 3.2409 · validación 3.2195 · 4796 tokens/s · 681.7 s
   paso  600 · pérdida 2.8809 · validación 3.1526 · 4523 tokens/s · 789.4 s
   paso  700 · pérdida 3.0713 · validación 3.1140 · 2745 tokens/s · 896.0 s
   paso  702 · validación 3.1132
   «Once upon a time, there was a little» → la siguiente más probable:
     antes  : '␣valley' 0.0 %, '␣smallest' 0.0 %, '␣Earth' 0.0 %, 'et' 0.0 %, '".' 0.0 %
     despues: '␣girl' 42.6 %, '␣boy' 25.2 %, '␣bird' 3.7 %, '␣cat' 1.9 %, '␣dog' 1.8 %
```

## El entrenamiento de 15 minutos (`/usr/bin/time -v`: 15 min 13 s, 1.215.852 kB de pico)

```bash
uv run python -m llm.train --data data/tinystories-valid --out runs/tiny --max-minutes 15
```

```text
Modelo de 3.413.120 parámetros · 5.189.519 tokens de entrenamiento
paso     0 · validación 9.2185
paso    10 · pérdida 9.1802 · lr 9.00e-05 · 3.105 tokens/s
paso    20 · pérdida 9.0118 · lr 1.90e-04 · 882 tokens/s
paso    30 · pérdida 8.6036 · lr 2.90e-04 · 2.452 tokens/s
paso    40 · pérdida 8.0517 · lr 3.90e-04 · 1.499 tokens/s
paso    50 · pérdida 7.3652 · lr 4.90e-04 · 1.142 tokens/s
paso    60 · pérdida 6.7222 · lr 5.90e-04 · 1.452 tokens/s
paso    70 · pérdida 6.2312 · lr 6.90e-04 · 2.920 tokens/s
paso    80 · pérdida 5.8883 · lr 7.90e-04 · 1.990 tokens/s
paso    90 · pérdida 5.5498 · lr 8.90e-04 · 1.600 tokens/s
paso   100 · pérdida 5.3310 · lr 9.90e-04 · 2.981 tokens/s · validación 5.2476
paso   110 · pérdida 4.9291 · lr 1.00e-03 · 1.138 tokens/s
paso   120 · pérdida 4.7685 · lr 9.98e-04 · 4.969 tokens/s
paso   130 · pérdida 4.5140 · lr 9.96e-04 · 3.124 tokens/s
paso   140 · pérdida 4.3400 · lr 9.93e-04 · 3.511 tokens/s
paso   150 · pérdida 4.0034 · lr 9.89e-04 · 3.049 tokens/s
paso   160 · pérdida 4.1966 · lr 9.84e-04 · 2.885 tokens/s
paso   170 · pérdida 3.9981 · lr 9.79e-04 · 3.987 tokens/s
paso   180 · pérdida 3.9931 · lr 9.72e-04 · 1.729 tokens/s
paso   190 · pérdida 3.9147 · lr 9.65e-04 · 4.327 tokens/s
paso   200 · pérdida 3.7919 · lr 9.56e-04 · 3.385 tokens/s · validación 3.8627
paso   210 · pérdida 3.7505 · lr 9.47e-04 · 4.927 tokens/s
paso   220 · pérdida 3.6999 · lr 9.37e-04 · 4.583 tokens/s
paso   230 · pérdida 3.7330 · lr 9.27e-04 · 5.168 tokens/s
paso   240 · pérdida 3.7625 · lr 9.15e-04 · 4.292 tokens/s
paso   250 · pérdida 3.6356 · lr 9.03e-04 · 5.210 tokens/s
paso   260 · pérdida 3.7235 · lr 8.90e-04 · 4.466 tokens/s
paso   270 · pérdida 3.5773 · lr 8.77e-04 · 4.340 tokens/s
paso   280 · pérdida 3.5424 · lr 8.62e-04 · 3.905 tokens/s
paso   290 · pérdida 3.5160 · lr 8.48e-04 · 4.248 tokens/s
paso   300 · pérdida 3.6585 · lr 8.32e-04 · 4.805 tokens/s · validación 3.5129
paso   310 · pérdida 3.3495 · lr 8.16e-04 · 4.897 tokens/s
paso   320 · pérdida 3.6212 · lr 8.00e-04 · 4.180 tokens/s
paso   330 · pérdida 3.3772 · lr 7.83e-04 · 4.840 tokens/s
paso   340 · pérdida 3.3843 · lr 7.65e-04 · 4.066 tokens/s
paso   350 · pérdida 3.4086 · lr 7.47e-04 · 3.726 tokens/s
paso   360 · pérdida 3.4576 · lr 7.29e-04 · 5.191 tokens/s
paso   370 · pérdida 3.4426 · lr 7.10e-04 · 5.057 tokens/s
paso   380 · pérdida 3.2241 · lr 6.91e-04 · 4.793 tokens/s
paso   390 · pérdida 3.2785 · lr 6.72e-04 · 5.202 tokens/s
paso   400 · pérdida 3.3048 · lr 6.52e-04 · 5.194 tokens/s · validación 3.3262
paso   410 · pérdida 3.5058 · lr 6.32e-04 · 2.892 tokens/s
paso   420 · pérdida 3.2487 · lr 6.12e-04 · 2.899 tokens/s
paso   430 · pérdida 3.3193 · lr 5.92e-04 · 3.107 tokens/s
paso   440 · pérdida 3.1482 · lr 5.72e-04 · 2.588 tokens/s
paso   450 · pérdida 3.3648 · lr 5.52e-04 · 2.900 tokens/s
paso   460 · pérdida 3.1269 · lr 5.32e-04 · 1.151 tokens/s
paso   470 · pérdida 3.3851 · lr 5.12e-04 · 4.521 tokens/s
paso   480 · pérdida 3.1474 · lr 4.92e-04 · 4.263 tokens/s
paso   490 · pérdida 3.1547 · lr 4.72e-04 · 4.754 tokens/s
paso   500 · pérdida 3.2409 · lr 4.52e-04 · 4.796 tokens/s · validación 3.2195
paso   510 · pérdida 3.1888 · lr 4.32e-04 · 4.025 tokens/s
paso   520 · pérdida 3.2019 · lr 4.13e-04 · 3.306 tokens/s
paso   530 · pérdida 3.0707 · lr 3.94e-04 · 4.477 tokens/s
paso   540 · pérdida 3.0155 · lr 3.75e-04 · 4.282 tokens/s
paso   550 · pérdida 3.0341 · lr 3.57e-04 · 4.930 tokens/s
paso   560 · pérdida 2.9157 · lr 3.39e-04 · 4.323 tokens/s
paso   570 · pérdida 3.2198 · lr 3.21e-04 · 3.557 tokens/s
paso   580 · pérdida 3.0050 · lr 3.04e-04 · 2.163 tokens/s
paso   590 · pérdida 3.1482 · lr 2.87e-04 · 4.466 tokens/s
paso   600 · pérdida 2.8809 · lr 2.71e-04 · 4.523 tokens/s · validación 3.1526
paso   610 · pérdida 3.0649 · lr 2.55e-04 · 4.653 tokens/s
paso   620 · pérdida 3.0776 · lr 2.40e-04 · 4.185 tokens/s
paso   630 · pérdida 3.1419 · lr 2.26e-04 · 4.598 tokens/s
paso   640 · pérdida 3.2078 · lr 2.12e-04 · 3.872 tokens/s
paso   650 · pérdida 2.9880 · lr 1.99e-04 · 4.801 tokens/s
paso   660 · pérdida 3.3634 · lr 1.87e-04 · 4.961 tokens/s
paso   670 · pérdida 3.2313 · lr 1.76e-04 · 3.485 tokens/s
paso   680 · pérdida 3.1494 · lr 1.65e-04 · 4.344 tokens/s
paso   690 · pérdida 3.0642 · lr 1.55e-04 · 4.182 tokens/s
paso   700 · pérdida 3.0713 · lr 1.45e-04 · 2.745 tokens/s · validación 3.1140
Se acabó el tiempo (15.0 min) en el paso 702
Final: paso 702 · validación 3.1132 · guardado en runs/tiny/step_000702.pt
```

| Criterio de la especificación | Objetivo | Resultado |
|---|---|---|
| NFR-aprende | validación < 5,0 en ≤ 15 min | **3,1132** en 15 min (702 pasos) ✓ |
| NFR-memoria | ≤ 4 GB | **1,2 GB** ✓ |
| NFR-prepare | ≤ 1 min | **4,5 s** (7,9 s con el arranque) ✓ |

## Qué mirar

- **La validación baja junto a la de entrenamiento** (5,25 → 3,86 → 3,51 → 3,33 → 3,22 → 3,15 → 3,11): el modelo aprende el lenguaje de los cuentos, no los memoriza.
- **El ritmo del principio era más lento** (unos 1.000-3.000 tokens/s) porque mientras tanto yo estaba trabajando en la misma máquina; al final, unos 4.500 tokens/s. Por eso llegó a 702 de los 800 pasos planeados.
- **Lo que apuesta tras «Once upon a time, there was a little»**: antes, palabras al azar con 0,0 %; después, «girl» 42,6 %, «boy» 25,2 %, «bird», «cat», «dog».

---

# Parte 2 — El código

## `get_batch` · [`training/data.py`](../../src/llm/training/data.py)

```python
    starts = torch.randint(0, len(tokens) - context_length, (batch_size,), generator=generator).numpy()
    window = starts[:, None] + np.arange(context_length + 1)
    chunks = torch.from_numpy(tokens[window].astype(np.int64))
    return chunks[:, :-1], chunks[:, 1:]
```

- `starts`: dónde empieza cada trozo, al azar, con un **generador propio**: como su estado va en el checkpoint, retomar elige los mismos trozos.
- `window`: una tabla de posiciones (lote × 129). `tokens[window]` copia los 129 tokens de cada trozo de una vez.
- Entradas = los 128 primeros; objetivos = los 128 últimos. Es decir, **el mismo trozo desplazado una posición**.

## `train_one_step` · [`training/loop.py`](../../src/llm/training/loop.py)

El ciclo del PR #22 en 6 líneas: `cosine_learning_rate` → `get_batch` → `zero_grad` → `cross_entropy` → `backward` → `clip_gradient_norm` → `step`.

## `run_training` · [`train.py`](../../src/llm/train.py)

- Sin `--resume`: escribe `run.json`, **guarda el paso 0** (el «antes», para comparar en el PR 7) y mide la validación inicial.
- Con `--resume`: lee `run.json` y carga el último `step_*.pt`.
- Bucle: para por pasos (`--steps`, que también fija el programa de learning rate) o por tiempo (`--max-minutes`). Si la pérdida no es un número finito, lanza un error y el último checkpoint queda intacto.
- `metrics.jsonl`: una línea por paso con pérdida, learning rate y velocidad (y `val_loss` cada 100 pasos). De ahí sale la curva de la página visual.
