# Parada parcial — Entrenar el Transformer en tu CPU (antes del merge de TK-transformer-6)

Objetivo: ver con tus propios ojos que el modelo aprende de los cuentos (criterio AC-cpu-15min).

## 1. Preparar los datos (≈ 10 s)

```bash
cd ~/projects/llm-desde-cero
git checkout feat/transformer-6-entrenamiento && uv sync
uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \
    --input data/TinyStoriesV2-GPT4-valid.txt --out data/tinystories-valid
```

Qué deberías ver: unos 5,2 millones de tokens de entrenamiento y 272.000 de validación.

## 2. Entrenar 15 minutos

```bash
uv run python -m llm.train --data data/tinystories-valid --out runs/mio --max-minutes 15
```

- [ ] Cada 10 pasos aparece una línea con la pérdida; empieza cerca de 9,2 y baja.
- [ ] Cada 100 pasos aparece la «validación» (cuentos no vistos) y también baja.
- [ ] Al final, la validación queda por debajo de 5,0.

## 3. Parar y retomar (opcional)

Corta con Ctrl+C a mitad y luego:

```bash
uv run python -m llm.train --out runs/mio --resume --max-minutes 5
```

- [ ] Dice «Retomando desde el paso N», donde N es el último múltiplo de 200 guardado.

## 4. Ver la curva

```bash
uv run python scripts/visual_entrenamiento.py runs/mio
```

Y abre `docs/visual/entrenamiento.html`, o la versión servida en tu red de Tailscale.
