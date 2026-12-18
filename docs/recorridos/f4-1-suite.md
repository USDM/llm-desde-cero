# Recorrido — TK-inferencia-1: las promesas de la fase 4, escritas como tests

> PR #31 · Issue #27 · Especificación: [`specs/FEAT-inferencia-evaluacion/02b-module-v1.md`](../../specs/FEAT-inferencia-evaluacion/02b-module-v1.md)

**En una frase.** Antes de construir la fase 4 dejamos escritas, como tests, sus **16 promesas**
(4 del KV cache, 7 de top-k/top-p y 5 de la evaluación), con un esqueleto que declara cada pieza
nueva sin implementarla, y ampliamos el vigilante para que también revise `evaluation.py`.

> 🎬 **Página visual**: [`docs/visual/fase4-promesas.html`](../visual/fase4-promesas.html), con cada promesa explicada con un dibujo y cómo se comprobará
> (se regenera con `uv run python scripts/visual_suite_inferencia.py`).

## El esqueleto: qué piezas nuevas se declaran

| Pieza | Dónde | Se implementa en |
|---|---|---|
| `KVCache` (y el parámetro `cache` de la atención) | `model/attention.py` | TK-inferencia-2 |
| `GenerationCache` (y `cache` en `TransformerLM.forward`) | `model/transformer.py` | TK-inferencia-2 |
| `use_cache` en `generate` (hoy `False`; pasará a `True`) | `model/generation.py` | TK-inferencia-2 |
| `filter_logits`, `top_k` / `top_p` en `choose_next_token` y `generate` | `model/generation.py` | TK-inferencia-3 |
| `perplexity`, `build_cloze_exam`, `score_cloze_exam` | `evaluation.py` (nuevo) | TK-inferencia-4 |
| comando `llm.evaluate` | `evaluate.py` (nuevo) | TK-inferencia-4 |

Todo lo que ya funcionaba sigue igual: los 68 tests de las fases 1 y 2 pasan sin tocarse.

## El mapa de promesas (leído de los tests)

```bash
uv run python scripts/fabrica_suite_inferencia.py
```

```text
━━ TK-inferencia-2 · KV cache
   test_con_cache_salen_las_mismas_puntuaciones
        AC-cache-logits: de una vez = token a token con caché.
   test_con_y_sin_cache_el_mismo_texto_incluso_pasando_la_ventana
        AC-cache-texto: contexto 16, 3 de comienzo + 40 nuevos → se pasa de la ventana.
   test_pasarse_del_contexto_con_cache_da_error
        ERR-cache-llena.

━━ TK-inferencia-3 · top-k y top-p
   test_top_k_1_es_elegir_la_mas_probable
        AC-topk.
   test_top_k_5_nunca_elige_fuera_de_las_5_mejores
        AC-topk.
   test_top_p_ejemplo_a_mano
        AC-topp: [50 %, 30 %, 15 %, 5 %] con p = 0,7 → solo quedan las dos primeras.
   test_top_p_muy_pequeno_es_elegir_la_mas_probable
        AC-topp.
   test_filtros_invalidos_dan_error
        ERR-filtros.

━━ TK-inferencia-4 · perplejidad, examen y llm.evaluate
   test_perplejidad_de_un_modelo_que_reparte_igual_es_el_vocabulario
        AC-perplejidad.
   test_perplejidad_es_e_elevado_a_la_perdida
        AC-perplejidad.
   test_el_examen_es_siempre_el_mismo_y_esta_bien_formado
        AC-examen / R-examen.
   test_un_modelo_que_sabe_las_respuestas_saca_100
        AC-examen.
   test_evaluate_sin_entrenamiento_da_error_claro
        Comando llm.evaluate con una carpeta que no existe.
```

## Cómo comprueban las promesas (tres trucos nuevos)

- **«De una vez = poco a poco»** (KV cache): procesamos una frase entera de golpe y luego la misma
  frase token a token con caché. Las puntuaciones tienen que coincidir. Si la caché guardara algo
  mal, se notaría.
- **Un modelo de mentira que reparte por igual** (`EvenModel`): da la misma puntuación a todas las
  palabras. Su perplejidad tiene que ser **exactamente** el tamaño del vocabulario, porque «duda entre
  todas por igual». Es la prueba de que la fórmula está bien.
- **Un modelo de mentira que se sabe el examen** (`OracleModel`): tiene que sacar un **100 %**. Si
  sacara menos, el error estaría en cómo se puntúa el examen, no en el modelo.

`uv run pytest` → **69 passed, 16 xfailed** (los 16 son las promesas pendientes).
