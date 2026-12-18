# Parada completa — Fase 4 entera (antes del merge de TK-inferencia-4)

Objetivo: comprobar los criterios de éxito de la fase 4: generar es más rápido con la caché, top-k y
top-p cambian el texto, y un número dice cuánto mejoró el modelo en cada checkpoint.

## 1. La tabla de evaluación

```bash
cd ~/projects/llm-desde-cero && git checkout feat/inferencia-4-evaluar && uv sync
uv run python -m llm.evaluate --run runs/tiny
```

- [ ] Sale una fila por checkpoint (0, 200, 400, 600, 702) en menos de 60 s cada una.
- [ ] La perplejidad baja de ≈ 10.000 a ≈ 24, y top-1 / top-5 suben de 0 % a ≈ 28 % / 45 %.
- [ ] Si lo vuelves a ejecutar, salen **los mismos** números.

```bash
uv run python -m llm.evaluate --run runs/no-existe
```

- [ ] Da `error: No existe runs/no-existe/run.json…`.

## 2. Filtros y caché

```bash
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 1.5
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --temperature 1.5 --top-k 40
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --top-p 0.9
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --timing
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time" --timing --no-cache
```

- [ ] Con `--top-k 40` el texto a temperatura 1,5 es bastante más ordenado.
- [ ] Con y sin caché el texto es idéntico, y con caché tarda menos.

## 3. La página visual

Recorre `docs/visual/evaluar.html` (o http://servidor-privado:8765/evaluar.html).

- [ ] Puedes explicar con tus palabras qué es la perplejidad y por qué el modelo recién nacido da ≈ 10.000.
