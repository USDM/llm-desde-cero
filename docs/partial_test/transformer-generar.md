# Parada completa — El modelo escribe (antes del merge de TK-transformer-7)

Objetivo: comprobar el criterio de éxito de la necesidad: le das «Once upon a time» y continúa el cuento, mejor que antes de entrenar.

Necesitas un entrenamiento (el de la parada del PR #23, `runs/mio`, o el que ya hay en `runs/tiny`).

## 1. Antes y después

```bash
cd ~/projects/llm-desde-cero && git checkout feat/transformer-7-generar && uv sync
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --step 0
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time"
```

- [ ] Con `--step 0` salen palabras sin sentido.
- [ ] Sin `--step` (el último checkpoint) sale algo con forma de cuento.

## 2. Tus propios comienzos

```bash
uv run python -m llm.generate --run runs/tiny --prompt "Tom and his dog"
uv run python -m llm.generate --run runs/tiny --prompt "The little bird was sad because"
```

- [ ] Continúa con algo relacionado con lo que escribiste.

## 3. La temperatura

```bash
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 0
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 1.5
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --seed 7
```

- [ ] Con 0 es más repetitivo; con 1,5, más caótico; con otra semilla, otro cuento.

## 4. La página visual

Recorre `docs/visual/generar.html` (o la versión de tu red de Tailscale) y mueve el control de temperatura.

- [ ] Puedes explicar con tus palabras qué hace cada pieza con los números que entran (criterio de éxito de la necesidad).
