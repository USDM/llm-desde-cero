# Recorrido — TK-gpu-4: todo listo para alquilar

> 🎬 **Explicación visual principal**: [`docs/visual/herramientas.html`](../visual/herramientas.html) (se regenera con `uv run python scripts/visual_herramientas.py`).
>
> Código: [`compare.py`](../../src/llm/compare.py) · [`scripts/gpu/preparar_maquina.sh`](../../scripts/gpu/preparar_maquina.sh) · [`scripts/gpu/prueba_humo.sh`](../../scripts/gpu/prueba_humo.sh) · [`scripts/gpu/barrido.sh`](../../scripts/gpu/barrido.sh) · **[Guía](../gpu/guia.md)** · Issue #42 · Ficha: [Comparar entrenamientos](../sistema/casos-de-uso/comparar-entrenamientos.md) (nueva)

**En una frase.** Se alquila la máquina una sola vez, y la sesión es una lista de comandos ya ensayados:
- un script deja la máquina lista (torch con CUDA y los 541,6 M tokens);
- la **prueba de humo** compara GPU con CPU y mide la velocidad antes de gastar en serio;
- el **barrido** entrena 12 veces el tamaño S (4 learning rates × 3 lotes) y elige el mejor con `llm.compare`;
- la **ley de escala** entrena XS, S, M y L con esa elección;
- al final se descarga todo y se **apaga**.

En total, ≈ 2,5 h de cálculo y ≈ 1,8 USD estimados.

## Parada completa: el ensayo en casa (hecho en esta máquina)

```bash
DEVICE=cpu bash scripts/gpu/prueba_humo.sh           # 2 min 20 s → ✓ OK, puedes lanzar
ENSAYO=1 DEVICE=cpu bash scripts/gpu/barrido.sh todo # 10 min (máquina cargada) → LR=0.003 BATCH=8
```

## La salida real

```bash
uv run python scripts/fabrica_herramientas.py
```

```text
━━ Barrido en la GPU: 12 entrenamientos del tamaño S, 20,000,000 tokens cada uno (contexto 256)
   lr 0.0003  lote  32 →  2441 pasos · calentamiento  48 · medir cada 122 · ≈ 3.3 min
   lr 0.0003  lote  64 →  1220 pasos · calentamiento  24 · medir cada  61 · ≈ 3.3 min
   lr 0.0003  lote 128 →   610 pasos · calentamiento  12 · medir cada  30 · ≈ 3.3 min
   lr 0.001   lote  32 →  2441 pasos · calentamiento  48 · medir cada 122 · ≈ 3.3 min
   lr 0.001   lote  64 →  1220 pasos · calentamiento  24 · medir cada  61 · ≈ 3.3 min
   lr 0.001   lote 128 →   610 pasos · calentamiento  12 · medir cada  30 · ≈ 3.3 min
   lr 0.003   lote  32 →  2441 pasos · calentamiento  48 · medir cada 122 · ≈ 3.3 min
   lr 0.003   lote  64 →  1220 pasos · calentamiento  24 · medir cada  61 · ≈ 3.3 min
   lr 0.003   lote 128 →   610 pasos · calentamiento  12 · medir cada  30 · ≈ 3.3 min
   lr 0.01    lote  32 →  2441 pasos · calentamiento  48 · medir cada 122 · ≈ 3.3 min
   lr 0.01    lote  64 →  1220 pasos · calentamiento  24 · medir cada  61 · ≈ 3.3 min
   lr 0.01    lote 128 →   610 pasos · calentamiento  12 · medir cada  30 · ≈ 3.3 min
━━ Ley de escala en la GPU (lote 64 de ejemplo; el script usa el lote del mejor del barrido)
   XS:  1,386,816 parámetros ·  27,736,320 tokens →   1692 pasos · guardar cada   338 · ≈ 4.6 min (tope 15)
    S:  3,413,120 parámetros ·  68,262,400 tokens →   4166 pasos · guardar cada   833 · ≈ 11.4 min (tope 30)
    M: 10,235,136 parámetros · 204,702,720 tokens →  12494 pasos · guardar cada  2498 · ≈ 34.1 min (tope 60)
    L: 18,301,824 parámetros · 366,036,480 tokens →  22341 pasos · guardar cada  4468 · ≈ 61.0 min (tope 120)
━━ Total estimado: 150.7 min ≈ 1.76 USD a 100,000 tokens/s y 0.7 USD/h
━━ Ensayo en CPU: prueba de humo, pérdida tras 20 pasos {'dispositivo': 8.59027, 'cpu': 8.59027} · barrido → LR=0.003 BATCH=8
   barrido-lr1e-3-b8     3,413,120 parámetros ·  26,624 tokens · validación 8.1921 · 1.92 min
   barrido-lr3e-3-b8     3,413,120 parámetros ·  24,576 tokens · validación 6.8154 · 2.01 min
   escala-S              3,413,120 parámetros ·  75,776 tokens · validación 5.2124 · 3.01 min
   escala-XS             1,386,816 parámetros ·  38,912 tokens · validación 7.2572 · 1.93 min
```

## Qué mirar

- **El barrido mantiene los tokens y cambia los pasos.** Con lote 128 hay 610 pasos y con lote 32, 2.441; las 12 casillas leen los mismos 20 M tokens.
- **El modelo L hace 22.341 pasos.** Calienta 446, mide cada 1.117 y guarda cada 4.468.
- **Topes:** cada entrenamiento tiene un tope de minutos de aproximadamente el doble de lo estimado. Si la GPU va más lenta, se para y guarda en vez de seguir cobrando.
- **Si un learning rate rompe la pérdida** (puede pasar con 0,01), el script lo apunta y sigue con el siguiente.

---

# Parte 2 — El código

## `llm.compare`

```python
final = next((r for r in reversed(validation) if r.get("final")), validation[-1] if validation else None)
"tokens_vistos": steps * settings["batch_size"] * config.context_length,
...
return min(measured, key=lambda row: row["validacion"])     # --best
```

## Las cuentas de `barrido.sh`

```bash
local pasos=$(( tokens / (lote * CONTEXTO) ))
local calentamiento=$(( pasos / 50 > 10 ? pasos / 50 : 10 ))
local medir=$(( pasos / 20 > 1 ? pasos / 20 : 1 ))
local guardar=$(( pasos / checkpoints > 1 ? pasos / checkpoints : 1 ))
```

La fábrica (`schedule()`) hace estas mismas cuentas en Python, para que la página muestre lo que el script hará de verdad.

## torch con CUDA (`preparar_maquina.sh`)

```bash
for indice in cu132 cu130 cu126; do
  uv pip install --reinstall torch --index-url "https://download.pytorch.org/whl/$indice" \
    && uv run --no-sync python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" && break
done
```

torch 2.16 solo existe para CUDA 13.2 (cu132), y eso exige un driver reciente. Si la máquina alquilada tiene un driver más viejo, el script prueba cu130 y cu126, que traen torch 2.14.1; nuestro código funciona con ambos. Después deja puesto `UV_NO_SYNC=1`, para que ningún `uv run` vuelva a instalar el torch de CPU.
