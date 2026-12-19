# Un modelo de lenguaje, desde cero

Cómo funciona por dentro un modelo de lenguaje y cómo se construye uno, pieza a pieza: tokenizador,
Transformer, entrenamiento, generación y evaluación, escritos a mano en Python y PyTorch y explicados en
español con dibujos y con los números reales de un modelo entrenado aquí (3,4 millones de parámetros,
cuentos de TinyStories).

La idea es **entender cada pieza implementándola**, no llegar rápido a un modelo grande. El temario sigue
el del curso CS336 de Stanford («Language Modeling from Scratch»).

## Por dónde empezar

| Si quieres… | Empieza aquí |
|---|---|
| Entenderlo sin programar (unos 20 minutos) | [La fábrica entera](https://model.urielsdm.com/global.html): un mismo texto recorre el modelo en nueve estaciones, con dibujos paso a paso |
| Leerlo con calma | [El libro (PDF, 89 páginas)](https://model.urielsdm.com/libro/llm-desde-cero.pdf), también en [`docs/libro/`](docs/libro/) |
| Ver el código funcionando | [El código, paso a paso](https://model.urielsdm.com/codigo-bpe.html): las funciones del modelo ejecutadas línea a línea con ejemplos reales |
| Ver cómo se construyó | [`docs/historial/`](docs/historial/): cada pull request, en orden, con qué se hizo, por qué y cómo se comprobó |
| Todas las páginas | [model.urielsdm.com](https://model.urielsdm.com) |

## Cómo se trabajó

Cada fase se hizo en pull requests pequeños con el mismo método:
1. **Promesas primero:** cada comportamiento se escribe como un test que falla, antes de escribir el código.
2. **Código:** después se escribe el código hasta que pasan.
3. **Fichas:** cada pieza tiene su ficha en [`docs/sistema/`](docs/sistema/), anclada a líneas concretas del código.
4. **Página visual y recorrido:** cada PR trae una página que lo explica y un recorrido en [`docs/recorridos/`](docs/recorridos/).
5. **Certificación:** al final de cada fase hay una certificación que dice qué se cumplió y qué riesgos se aceptan.

## Hoja de ruta

| Fase | Pieza | Clases | Estado |
|---|---|---|---|
| 1 | Tokenizador BPE desde cero | 1 | ✅ hecha |
| 2 | Transformer desde cero (RMSNorm, RoPE, SwiGLU, atención, AdamW, bucle de entrenamiento) | 2–3 | ✅ hecha |
| 3 | Primer entrenamiento real (TinyStories, GPU alquilada), barrido de LR/batch, mini ley de escala | 9, 11 | código listo y ensayado; falta la sesión de GPU ([guía](docs/gpu/guia.md)) |
| 4 | Inferencia (KV cache, sampling) y evaluación (perplejidad, benchmarks) | 10, 12 | ✅ certificada ([PR #35](docs/historial/pr-35.md)) |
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


## Estructura

- `src/llm/`: el código del modelo, un módulo por pieza.
- `tests/`: las pruebas de cada pieza (`uv run pytest`).
- `scripts/`: las «fábricas» que calculan los números reales, generan las páginas visuales y el libro.
- `docs/visual/`: las páginas visuales (las mismas de model.urielsdm.com).
- `docs/libro/`: el libro en PDF.
- `docs/historial/`: la historia de cada PR.
- `docs/recorridos/` y `docs/sistema/`: los recorridos de cada PR y las fichas de cada pieza.
- `docs/notas/`: notas de aprendizaje por clase.
- `data/` y `runs/`: datos descargados y entrenamientos (no se versionan).

## Licencia

- El código: [MIT](LICENSE).
- El libro, las páginas visuales y la documentación: [CC BY 4.0](LICENSE-CONTENIDO.md).
