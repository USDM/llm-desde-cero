# LLM desde cero

Proyecto de aprendizaje: construir un modelo de lenguaje pieza a pieza,
siguiendo un temario tipo Stanford CS336 ("Language Modeling from Scratch").

La idea es **entender cada pieza implementándola**, no llegar rápido a un
modelo grande. Cada fase deja algo que funciona y tiene tests.

## Hoja de ruta

| Fase | Pieza | Clases | Estado |
|---|---|---|---|
| 1 | Tokenizador BPE desde cero | 1 | ✅ hecha |
| 2 | Transformer desde cero (RMSNorm, RoPE, SwiGLU, atención, AdamW, bucle de entrenamiento) | 2–3 | ✅ hecha |
| 3 | Primer entrenamiento real (TinyStories, GPU alquilada), barrido de LR/batch, mini ley de escala | 9, 11 | código listo y ensayado; falta la sesión de GPU ([guía](docs/gpu/guia.md)) |
| 4 | Inferencia (KV cache, sampling) y evaluación (perplejidad, benchmarks) | 10, 12 | ✅ certificada (PR #35) |
| 5 | Datos: filtrado, deduplicación y mezcla (p. ej. un trozo de FineWeb; posible paso a español) | 13–14 | pendiente |
| 6 | Post-training: SFT y GRPO con recompensas verificables | 15–16 | pendiente |
| 7 | Extras: kernels Triton, MoE, paralelismo, multimodalidad | 4–8, 17 | opcional |

## Hardware

La máquina local no tiene GPU: aquí se escribe el código, se pasan los tests y
se hacen entrenamientos diminutos en CPU. Los entrenamientos reales (fase 3 en
adelante) se harán en una GPU alquilada por horas.

## Uso

```bash
uv sync          # instala dependencias (torch CPU, einops, pytest)
uv run pytest    # corre los tests
./scripts/descargar_tinystories.sh   # baja TinyStories (validación, 22,5 MB) a data/

# Tokenizador (fase 1)
uv run python -m llm.tokenizer train --input data/TinyStoriesV2-GPT4-valid.txt --vocab-size 10000 --out tokenizers/tinystories-10k
uv run python -m llm.tokenizer encode --tokenizer tokenizers/tinystories-10k "Once upon a time"
uv run python -m llm.tokenizer decode --tokenizer tokenizers/tinystories-10k 427 437 259 396

# Transformer (fase 2)
uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k --input data/TinyStoriesV2-GPT4-valid.txt --out data/tinystories-valid
uv run python -m llm.train --data data/tinystories-valid --out runs/tiny --max-minutes 15
uv run python -m llm.generate --run runs/tiny --prompt "Once upon a time"
```

Cada PR trae un recorrido en `docs/recorridos/` (la fábrica + el código explicado).

## Estructura

- `src/llm/` — el código del modelo, un módulo por pieza.
- `tests/` — tests de cada pieza.
- `docs/notas/` — notas de aprendizaje por clase.
- `data/` — datasets descargados (ignorado por git).

## Licencia

- El código: [MIT](LICENSE).
- El libro, las páginas visuales y la documentación: [CC BY 4.0](LICENSE-CONTENIDO.md).
