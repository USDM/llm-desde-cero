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

## 2026-12-18 — TK-5
- Uriel: «ok haz el merge y seguimos» → #21 mergeado, #14 cerrado. Tomado como opción A: la página
  visual es la explicación principal, el recorrido queda de referencia (anotado en CLAUDE.md).
- cross_entropy (logsumexp), AdamW (= torch.optim.AdamW en 10 pasos), coseno con calentamiento, recorte.
- 5 promesas en verde (60 passed, 8 xfailed; la suite tarda ~18 s por la prueba de memorizar).
- Ficha nueva INF-optimizacion (sirve_a provisional), sellada. 5 fichas, 49 anclas.
- Fábrica: un modelo pequeño memoriza «Once upon a time, there was a little cat.»: pérdida
  9,2269 → 0,0073 en 150 pasos; cada palabra correcta 0,01 % → ≈ 99 %. Gráfica de línea añadida a base_visual.js.
- 2026-12-18: Uriel pidió una sección final que conecte todos los cálculos; añadida («Cómo se conecta todo»: un peso seguido por todo el ciclo + tabla de conexiones) y fijada como regla para todas las páginas.
- 2026-12-18: Uriel pidió fórmulas en cada cajita de la cadena; añadidas (fórmula · con los números · qué significa), verificadas contra el código: suma de productos = puntuación, e^s/Σ = %, gradiente por regla de la cadena = PyTorch (−0,044760), AdamW paso a paso.

## 2026-12-18 — TK-6
- Uriel: «ok así mejor, haz el merge y seguimos» → pregunta frecuente añadida a la página del aprendizaje, #22 mergeado, #15 cerrado.
- Datos: 5.189.519 + 272.228 tokens en 4,5 s. Entrenamiento 15 min en esta CPU: 702 pasos (≈ 2,4 s/paso
  al principio porque trabajaba en paralelo; ≈ 0,9 s/paso al final), validación 9,2185 → 3,1132, 1,2 GB.
  NFR-aprende, NFR-memoria y NFR-prepare cumplidos. RT-1 no hizo falta.
- Tras «Once upon a time, there was a little»: «girl» 42,6 %, «boy» 25,2 %.
- 4 promesas en verde (64 passed, 4 xfailed). 3 fichas nuevas; sirve_a provisionales resueltos. 8 fichas, 65 anclas.
- Gráfica de línea con segunda serie (validación) en base_visual.js. Hoja de parada parcial escrita.
- 2026-12-18: Uriel pidió una frase que lo explique todo (como «tu frase, corregida»): recuadro «En una frase» al principio de las 4 páginas + pregunta frecuente «¿predice solo el final?» con la tabla de 8 predicciones a la vez. Regla en CLAUDE.md.
- 2026-12-18: pregunta frecuente «¿qué se hace con la validación?» añadida. Uriel pidió el merge sin hacer la parada parcial (residual: anotado para la certificación).

## 2026-12-18 — TK-7
- Uriel: «ok haz merge y continuamos» → pregunta frecuente de la validación añadida, #23 mergeado, #16 cerrado.
- generate + choose_next_token (muestreo a mano: acumulado + searchsorted), comando llm.generate.
- 4 promesas en verde: 68 passed, 0 pendientes. El test de parar en <|endoftext|> pasa a usar semilla
  (antes dependía del azar global, con ~0,04 % de probabilidad de fallar).
- Antes/después real (semilla 0, T 0,8): paso 0 → palabras al azar; paso 702 → cuento coherente.
- Ficha CU-generar-texto; 9 fichas, 72 anclas. Página visual con control de temperatura (verificado: 98,9 % a T=0,8 = código).

## 2026-12-18 — Cierre de construcción
- #24 mergeado, #17 cerrado. Validar: suite y fichas en verde en main; fábricas TK-2/3/4 = recorridos línea a línea. Entregar: 11-certificacion.md, pendiente de firma.
