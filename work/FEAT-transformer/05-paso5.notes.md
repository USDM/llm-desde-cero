# Acta — Paso 5 (construir) FEAT-transformer

## 2026-12-17 — TK-1
- Modalidad: automático + ahorro, un ticket (la de la fase 1). Issues: FEAT #10 · TK-1…7 = #11…#17.
- Suite: 30 promesas en xfail estricto por ticket; test anti-atajos (ast) en verde + test que vigila al vigilante.
- Comprobados a mano los números fijos de los tests (3.413.120 parámetros, LR 0,55, referencia RoPE).
- Fábrica: vigilante + marcas + mapa de promesas leído de los tests.
- 38 passed, 30 xfailed.

## 2026-12-17 — TK-2
- Uriel: «solo es el esqueleto, podríamos ir al siguiente» → #18 mergeado, #11 cerrado.
- Capas: 7 promesas en verde; vigilante limpio (nn.init.trunc_normal_ permitido: utilidad, no capa; anotado como DEC6).
- Ficha INF-modelo-transformer: `sirve_a` provisional (auto-referencia) porque el validador exige una
  ficha existente y los casos de uso nacen en TK-6/7. Propuesta para la metodología: permitir sirve_a
  vacío en piezas en construcción.
- 45 passed, 23 xfailed.

## 2026-12-17 — TK-3
- Uriel: «ok seguimos haz merge» → #19 mergeado, #12 cerrado. Preguntas frecuentes del PR #19
  (Embedding al azar, niveles de SwiGLU, matrices vs escalares, silu, capa de salida, softmax)
  añadidas a su recorrido en este PR (recomendado y no rechazado).
- RoPE (parejas intercaladas, buffers no persistentes), atención con máscara −∞ y √d, multi-cabeza con einops.
- 5 promesas en verde; vigilante limpio. 50 passed, 18 xfailed. Ficha v2 sellada.
- Fábrica en miniatura (2 cabezas de 2: giros visibles en el plano; matrices de atención por cabeza).

## 2026-12-18 — TK-4
- Uriel validó la página visual con scroll del PR #20 («ahora sí entendí, guárdalo… así las
  posteriores»): formato fijado en CLAUDE.md y memoria. #20 mergeado, #13 cerrado.
- Bloque pre-norm con atajos residuales, modelo completo, RoPE compartida, errores de contexto y cabezas.
- 5 promesas en verde (55 passed, 13 xfailed). Ficha v3 sellada (42 anclas).
- Piezas comunes de las páginas visuales extraídas a scripts/plantillas/base_visual.{css,js}.
- Página visual docs/visual/modelo.html (11 bloques, sin errores en jsdom; sin navegador real disponible).
