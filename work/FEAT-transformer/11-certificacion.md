# Certificación — FEAT-transformer (Transformer desde cero)

needId: NEC-mxrt3h8j-8kows4 · Need v1 · Module Spec v1 · Breakdown v1 · PR Plan v1
Estado: **pendiente de firma de Uriel**

## Qué podemos hacer ahora

Entrenar en la CPU un Transformer estilo Llama de 3,4 M parámetros, escrito pieza a pieza sin las
piezas hechas de PyTorch, con TinyStories, y pedirle que continúe un texto:

> Once upon a time, there was a little girl named Amy. Lily loved to play with her friends in the park. One day, Lucy saw a picture in the park…

## Qué se prometió y qué se comprobó

| Criterio (Module Spec v1, A.6) | Evidencia | Resultado |
|---|---|---|
| AC-capas-vs-oficiales | `tests/test_t2_capas.py`, `test_t3_atencion.py` | ✓ (tolerancia 1e-5) |
| AC-rope (referencia con complejos, longitud, distancia) | `test_t3_atencion.py` | ✓ |
| AC-causal | `test_no_mira_el_futuro` + fábrica del modelo | ✓ |
| AC-formas-parametros (3.413.120) | `test_t4_modelo.py` | ✓ |
| AC-perdida (= F.cross_entropy, también con logits enormes) | `test_t5_optimizacion.py` | ✓ |
| AC-adamw (= torch.optim.AdamW tras 10 pasos, 1e-6) | `test_t5_optimizacion.py` | ✓ |
| AC-lr-clip | `test_t5_optimizacion.py` | ✓ |
| AC-sobreajuste (memorizar un lote) | `test_un_modelo_minusculo_memoriza_un_lote` | ✓ |
| AC-retomar (10 pasos = 5 + guardar + cargar + 5, pesos idénticos) | `test_retomar_da_exactamente_lo_mismo_que_no_parar` | ✓ |
| AC-errores (datos, contexto, cabezas) | tests de TK-4 y TK-6 | ✓ |
| AC-sin-atajos (vigilante + vigilante del vigilante) | `tests/test_sin_atajos.py` | ✓ |
| AC-cpu-15min · NFR-aprende (< 5,0) · NFR-memoria (≤ 4 GB) | `runs/tiny`, `/usr/bin/time -v` | ✓ validación **9,22 → 3,11**, **1,2 GB** |
| NFR-prepare (≤ 1 min) | `llm.data prepare` | ✓ 4,5 s |
| NFR-tests (≤ 90 s) | `uv run pytest` | ✓ 68 passed en 8–29 s |
| AC-escribe (antes/después) | `llm.generate --step 0` vs. último | ✓ palabras al azar → cuento |

Fichas: 9, validador en verde (72 anclas). Recorridos: las fábricas de TK-2, TK-3 y TK-4 se
volvieron a ejecutar sobre `main` (2026-12-18) y todas sus líneas coinciden con lo publicado.
Páginas visuales: 6 (`docs/visual/`), sin errores de JavaScript en un navegador simulado.

## Entregas

| Ticket | PR | Issue |
|---|---|---|
| TK-1 Suite de pruebas y vigilante | #18 | #11 |
| TK-2 Capas básicas | #19 | #12 |
| TK-3 RoPE y atención | #20 | #13 |
| TK-4 Modelo completo | #21 | #14 |
| TK-5 Pérdida y AdamW | #22 | #15 |
| TK-6 Entrenar con TinyStories | #23 | #16 |
| TK-7 Generar texto | #24 | #17 |

## Validación (Pasos 7–9)

- Paso 7: no se hizo revisión adversarial, según el PR Plan v1 (rigor 1).
- Paso 8: suite local en verde en `main`; sin CI en GitHub Actions.
- Paso 9: Uriel revisó cada PR con su página visual y su recorrido, hizo muchas preguntas (las
  respuestas quedaron como preguntas frecuentes y secciones nuevas) y pidió cada merge.

## Residuales y riesgos aceptados

- **Paradas no ejecutadas por Uriel**: la parcial (entrenar 15 min, PR #23) y la completa
  (generar, PR #24). Uriel pidió el merge sin hacerlas; las hojas siguen en `docs/partial_test/`.
- El entrenamiento llegó a 702 de 800 pasos en 15 min (trabajo en paralelo en la máquina).
- El texto generado mezcla nombres y pierde el hilo: es lo esperable de 3,4 M parámetros y
  15 min de CPU (fase 3: GPU y más datos).
- Generar recalcula todo el texto en cada palabra (sin KV cache): lento con textos largos (fase 4).
- Entrenamiento y validación salen del mismo fichero; los cuentos duplicados no se han quitado (fase 5).
- La página visual de RoPE/atención y la del modelo completo aún no tienen la sección
  «Cómo se conecta todo» con fórmulas (propuesto para un PR aparte).

## Firma

- [ ] Uriel certifica que la FEAT cumple la necesidad v1 (o firma los residuales de arriba).
