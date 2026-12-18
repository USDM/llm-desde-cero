# Animaciones

Páginas animadas. Cada concepto se define con un dibujo antes de usarse, y cada paso es un bloque con
qué es · por qué · para qué · cómo · entrada · salida. Todo con los **números reales** del código (las genera un script que
ejecuta el modelo; no hay números escritos a mano).

| Pieza | Página | Cómo regenerarla |
|---|---|---|
| Atención y RoPE (PR #20) · **una página con scroll por bloques** | [atencion.html](atencion.html) | `uv run python scripts/visual_atencion.py ["tu frase"]` |
| Modelo completo (PR #21) | [modelo.html](modelo.html) | `uv run python scripts/visual_modelo.py ["tu frase"]` |
| Cómo aprende el modelo (PR #22) | [optimizacion.html](optimizacion.html) | `uv run python scripts/visual_optimizacion.py ["tu frase"]` |
| Entrenar con TinyStories (PR #23) | [entrenamiento.html](entrenamiento.html) | `uv run python scripts/visual_entrenamiento.py [runs/tiny]` |
| Generar texto (PR #24) | [generar.html](generar.html) | `uv run python scripts/visual_generar.py [runs/tiny]` |
| Las promesas de la fase 4 (PR #31) | [fase4-promesas.html](fase4-promesas.html) | `uv run python scripts/visual_suite_inferencia.py` |
| KV cache (PR #32) | [cache.html](cache.html) | `uv run python scripts/visual_cache.py` |
| top-k y top-p (PR #33) | [filtros.html](filtros.html) | `uv run python scripts/visual_filtros.py` |
| Perplejidad y examen (PR #34) | [evaluar.html](evaluar.html) | `uv run python scripts/visual_evaluar.py` |
| **La fábrica entera, con un mismo texto (PR #37)** | [global.html](global.html) | `uv run python scripts/visual_global.py` |
| Las promesas de la fase 3, la GPU y el coste (PR #45) | [fase3-promesas.html](fase3-promesas.html) | `uv run python scripts/visual_suite_gpu.py` |
| El mismo código en la CPU y en la GPU (PR #46) | [gpu.html](gpu.html) | `uv run python scripts/visual_gpu.py` |
| Todos los cuentos de TinyStories (PR #47) | [datos.html](datos.html) | `uv run python scripts/visual_datos.py` |
| Todo listo para alquilar (PR #48) | [herramientas.html](herramientas.html) | `uv run python scripts/visual_herramientas.py` |
| Atención y RoPE (PR #20) · en diapositivas | [atencion-diapositivas.html](atencion-diapositivas.html) | (el mismo comando genera las dos) |

Para verla: abre el `.html` en el navegador (doble clic), o sírvela con
`python3 -m http.server 8765` desde esta carpeta y entra en `http://localhost:8765/atencion.html`.
