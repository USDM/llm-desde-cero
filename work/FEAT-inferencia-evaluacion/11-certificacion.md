# Certificación — FEAT-inferencia-evaluacion (fase 4: inferencia rápida y evaluación)

needId: NEC-mxt7unqk-lcncfx · Need v1 · Module Spec v1 · Breakdown v1 · PR Plan v1
Estado: **certificada por Uriel** (merge del PR #35, 2026-12-18)

## Qué podemos hacer ahora

- **Generar más rápido y con el mismo texto.** El modelo guarda las claves y los valores de las palabras ya leídas (KV cache) y en cada vuelta solo calcula la palabra nueva.
- **Elegir mejor la palabra siguiente.** top-k y top-p quitan las palabras improbables antes de lanzar el azar.
- **Medir con números cuánto mejoró el modelo en cada checkpoint:**

| paso | perplejidad | top-1 | top-5 |
|---:|---:|---:|---:|
| 0 | 10.100,8 | 0 % | 0 % |
| 200 | 50,0 | 16 % | 29 % |
| 400 | 29,3 | 22 % | 43 % |
| 600 | 24,6 | 26 % | 42 % |
| 702 | 23,6 | 28 % | 45 % |

## Qué se prometió y qué se comprobó

| Criterio (Module Spec v1, A.5–A.6) | Evidencia | Resultado |
|---|---|---|
| AC-cache-logits (de una vez = token a token, 1e-5) | `tests/test_f4_inferencia.py -k cache` | ✓ |
| AC-cache-texto (mismos tokens, también pasando la ventana) | `tests/test_f4_inferencia.py -k cache` | ✓ |
| AC-topk | `tests/test_f4_inferencia.py -k top_k` | ✓ |
| AC-topp (ejemplo a mano, p pequeño = temperatura 0) | `tests/test_f4_inferencia.py -k top_p` | ✓ |
| AC-perplejidad (reparte igual → V; = e^pérdida) | `tests/test_f4_inferencia.py -k perplejidad` | ✓ |
| AC-examen (mismo examen, «oráculo» saca 100 %) | `tests/test_f4_inferencia.py -k examen` | ✓ |
| AC-errores (ERR-filtros, ERR-cache-llena) | `tests/test_f4_inferencia.py` | ✓ |
| AC-sin-atajos (vigila también `src/llm/evaluation.py`) | `tests/test_sin_atajos.py` | ✓ |
| AC-medido | PR #32 (`--timing`) y PR #34 (`llm.evaluate`) | ✓ salidas reales pegadas |
| NFR-eval (≤ 60 s por checkpoint) | `llm.evaluate` | ✓ entre 7 y 12 s; 772 MB |
| NFR-tests (≤ 90 s) | `uv run pytest` en `main` | ✓ 85 passed en 16 s |
| **NFR-cache (≥ 3× más rápido)** | `scripts/medir_cache.py`, `--timing` | **parcial: entre 2,0× y 3,8×** (riesgo aceptado, ver abajo) |

Criterio de éxito de la Need:
- **Mismo texto con y sin caché, y varias veces más rápido:** ✓ (con el matiz de NFR-cache).
- **Ver qué dejan fuera top-k y top-p:** ✓, en la página `filtros.html`.
- **Perplejidad y examen mejoran cuanto más entrenó el modelo:** ✓, en la tabla de arriba.
- **Saber explicarlos:** lo certifica Uriel con su firma.

**Otras comprobaciones**
- **Fichas:** 11, validador en verde (100 anclas).
- **Recorridos:** las fábricas de TK-3 (filtros) y TK-4 (evaluar) se volvieron a ejecutar sobre `main` el 2026-12-18, y todas sus líneas coinciden con lo publicado.
- **Páginas visuales nuevas:** 4 (`fase4-promesas`, `cache`, `filtros`, `evaluar`), sin errores de JavaScript en un navegador simulado.

## Entregas

| Ticket | PR | Issue |
|---|---|---|
| TK-1 Suite de pruebas (16 promesas) | #31 | #27 |
| TK-2 KV cache | #32 | #28 |
| TK-3 top-k y top-p | #33 | #29 |
| TK-4 Perplejidad y examen | #34 | #30 |

## Validación (Pasos 7–9)

- **Paso 7:** no se hizo revisión adversarial, según el PR Plan v1 (rigor 1).
- **Paso 8:** suite local en verde en `main`; no hay CI en GitHub Actions.
- **Paso 9:** Uriel revisó cada PR con su página visual y pidió cada merge. Sus preguntas sobre la caché (qué se guarda, qué es un bloque, qué son Q, K y V y cómo las usa la palabra nueva) quedaron como preguntas frecuentes en `cache.html`.

## Residuales y riesgos aceptados

- **NFR-cache no se cumple de forma estable (decisión A de Uriel, PR #32).**
  - Qué se midió: con caché se procesan 62 veces menos posiciones, pero en esta CPU compartida va entre 2,0× y 3,8× más rápido. En la última medición, la mejor tanda dio 2,6× y la mediana 2,5×.
  - Por qué: en un modelo tan pequeño, el coste fijo de cada vuelta domina.
  - Dónde está escrito: en la ficha INF-kv-cache.
- **El examen tiene 100 preguntas**, así que cada pregunta vale 1 %. Diferencias de 1–3 puntos son ruido, por ejemplo top-5 43 % → 42 % entre los pasos 400 y 600.
- **La perplejidad usa las primeras 512 ventanas** (65.536 tokens, ≈ 24 % de la validación). Con `--windows` se puede usar toda.
- **La caché solo acelera dentro de la ventana de 128 tokens.** Al pasarla, cada vuelta recalcula todo como antes.
- **Paradas completas no ejecutadas por Uriel.** Pidió el merge sin hacerlas; la hoja sigue en `docs/partial_test/inferencia-evaluar.md`.
- **Sigue pendiente de la fase 2:** añadir «Cómo se conecta todo» con fórmulas a las páginas de atención (#20) y del modelo (#21).

## Firma

- [x] Uriel certifica que la FEAT cumple la necesidad v1 (o firma los residuales de arriba).
