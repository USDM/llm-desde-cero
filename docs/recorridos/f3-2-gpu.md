# Recorrido — TK-gpu-2: el mismo código en la CPU y en la GPU

> 🎬 **Explicación visual principal**: [`docs/visual/gpu.html`](../visual/gpu.html) (se regenera con `uv run python scripts/visual_gpu.py`).
>
> Código: [`device.py`](../../src/llm/device.py) · [`train.py`](../../src/llm/train.py) · [`training/loop.py`](../../src/llm/training/loop.py) · [`training/optimizer.py`](../../src/llm/training/optimizer.py) (`clip_gradient_norm`) · [`training/checkpoint.py`](../../src/llm/training/checkpoint.py) · `evaluation.py`, `evaluate.py`, `generate.py`, `model/generation.py` · Issue #40 · Fichas: [Dispositivo](../sistema/infraestructura/dispositivo.md) (nueva), entrenar, optimización, checkpoint, generar, evaluar

**En una frase.** Un solo sitio (`device.py`) elige la GPU si hay y, en ella, bfloat16.
- El modelo viaja a la GPU antes de crear AdamW, y cada lote viaja en cada paso.
- Las multiplicaciones van en 16 bits dentro de autocast; los pesos, AdamW y la pérdida siguen en 32.
- El recorte espera a la GPU una sola vez por paso.
- Los checkpoints se leen en la CPU.
- En la CPU, los 10 pasos de prueba dan exactamente los mismos números que antes.

## La salida real

```bash
uv run python scripts/fabrica_gpu.py
```

```text
━━ Aquí: dispositivo cpu · precisión float32 · ¿GPU? False · torch 2.16.0+cpu
   pedir --device cuda: No hay ninguna GPU NVIDIA visible (torch.cuda.is_available() es False): usa --device cpu

━━ Guardia: 10 pasos en CPU
   paso  1: antes 5.8287343979 · ahora fp32 5.8287343979 · bf16 5.8289 (Δ +0.0002)
   paso  2: antes 5.8086667061 · ahora fp32 5.8086667061 · bf16 5.8086 (Δ -0.0001)
   paso  3: antes 5.7074155807 · ahora fp32 5.7074155807 · bf16 5.7072 (Δ -0.0002)
   paso  4: antes 5.7073597908 · ahora fp32 5.7073597908 · bf16 5.7077 (Δ +0.0004)
   paso  5: antes 5.7481675148 · ahora fp32 5.7481675148 · bf16 5.7480 (Δ -0.0001)
   paso  6: antes 5.7395448685 · ahora fp32 5.7395448685 · bf16 5.7392 (Δ -0.0003)
   paso  7: antes 5.7278323174 · ahora fp32 5.7278323174 · bf16 5.7276 (Δ -0.0003)
   paso  8: antes 5.8256697655 · ahora fp32 5.8256697655 · bf16 5.8256 (Δ -0.0001)
   paso  9: antes 5.7571620941 · ahora fp32 5.7571620941 · bf16 5.7566 (Δ -0.0006)
   paso 10: antes 5.7987022400 · ahora fp32 5.7987022400 · bf16 5.7991 (Δ +0.0004)
   ¿idénticas? True · diferencia máxima bf16 0.0006

━━ Un paso del modelo de runs/tiny con autocast bf16 (lote [32, 128], 32,768 bytes)
   Embedding sale en torch.float32 · una multiplicación sale en torch.bfloat16 · puntuaciones torch.bfloat16
   pérdida (en 32 bits) 3.1456 · la misma en fp32 3.1455 · puntuación que más cambia: 0.1317
   recorte: norma antes 0.4910132638101989 · ahora 0.4910132638101989 · factor 1.000000

━━ Pesos de W_Q en bf16: [[0.1317807, 0.1318359], [0.0613423, 0.0612793], [0.0334179, 0.0334473], [-0.0645139, -0.0644531], [-0.0720759, -0.0722656], [0.0784088, 0.0786133]] · error medio 0.141 % · máximo 0.387 %

━━ Velocidad hacia delante en esta CPU: {'fp32': 21909, 'bf16': 43553} tokens/s

━━ Checkpoint leído en cpu (paso 702)
━━ Perplejidad de runs/tiny según el largo de la ventana: 32: 25.59 · 64: 23.98 · 128: 23.55
```

## Qué mirar

- **fp32 idéntico:** los 10 pasos dan las mismas pérdidas que antes, hasta la última cifra (la guardia AC-cpu-identico está en verde).
- **bf16 cerca:** como mucho, 0,0006 de diferencia en 10 pasos. La promesa pedía menos de 0,05.
- **Tipos dentro de autocast:**
  - el Embedding se queda en float32, porque leer una fila no es multiplicar;
  - las multiplicaciones y las puntuaciones salen en bfloat16;
  - la pérdida se calcula en 32 bits.
- **Esta CPU tiene `avx512_bf16`** (AMD EPYC Zen 4): bf16 fue ~7 veces más rápido hacia delante.
- **Ventanas:** el mismo modelo da perplejidad 25,6 con ventanas de 32 y 23,6 con ventanas de 128. Por eso todos los modelos se comparan con `--window 128`.

---

# Parte 2 — El código

## `device.py`

```python
def pick_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ...
def pick_precision(name, device):
    if name == "auto":
        name = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    ...
def autocast(device, precision):
    if precision == torch.float32:
        return contextlib.nullcontext()          # en fp32 no cambia nada: mismos números
    return torch.autocast(device_type=device.type, dtype=precision)
```

## Un paso (`training/loop.py`)

```python
inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
optimizer.zero_grad()
with autocast(device, precision):
    logits = model(inputs)
loss = cross_entropy(logits.float(), targets)   # en fp32, .float() no copia nada
```

## El recorte (`training/optimizer.py`)

```python
total_norm = torch.sqrt(sum(gradient.pow(2).sum().double() for gradient in gradients))
scale = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
for gradient in gradients:
    gradient.mul_(scale)
return total_norm.item()
```

Las sumas se hacen en float64, igual que antes, cuando sumaban floats de Python. Multiplicar por 1 no cambia ningún número, y por eso el resultado es idéntico.

## Lo demás

- `train.py`: `--device`, `--precision`, `--compile` y los flags de tamaño. El modelo se mueve antes de crear AdamW.
- `read_checkpoint(path, device="cpu")`: usa `map_location`.
- `load_trained_model(run_dir, step, device)`: devuelve el modelo ya en su sitio.
- `generate`: los tokens viajan al modelo y las puntuaciones vuelven a la CPU para elegir, así que el azar es el mismo en cualquier dispositivo.
- `perplexity(…, window=)` y `llm.evaluate --window`.
