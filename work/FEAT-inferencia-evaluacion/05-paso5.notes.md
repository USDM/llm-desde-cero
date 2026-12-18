# Acta — Paso 5 (construir) FEAT-inferencia-evaluacion

## 2026-12-18 — TK-1
- Modalidad: automático + ahorro, un ticket. Issues: FEAT #26 · TK-1…4 = #27…#30.
- Esqueleto sin romper nada (generate mantiene use_cache=False hasta TK-2). 16 promesas en xfail estricto.
- Vigilante ampliado a src/llm/evaluation.py. Página visual añadida después de que Uriel preguntara por ella (me la había saltado por ser un PR de suite): docs/visual/fase4-promesas.html.
- 69 passed, 16 xfailed.
- Desviación: el esqueleto cambió firmas de funciones ancladas (atención, modelo, generate) aunque el plan decía «no toca piezas». Detectado por el validador tras el commit; corregido en el mismo PR: reanclar, revisar (cambios aditivos, comportamiento por defecto igual), límite de INF-modelo-transformer actualizado (estaba desfasado desde la fase 2), resellado. Avisado a Uriel.

## 2026-12-18 — TK-2
- Uriel: «haz merge y seguimos» → #31 mergeado, #27 cerrado.
- KV cache: 4 promesas en verde (73 passed, 12 xfailed). Texto idéntico con y sin caché en todas las medidas.
- Mejora: reservar el espacio una vez en vez de torch.cat (2,2× → 3,8× en la misma medición).
- **NFR-cache (≥ 3×) no se cumple de forma estable**: en esta CPU compartida (carga 2,5–4,8 de otros
  servicios) la mejor tanda de 9 dio entre 2,0× y 3,8× en 4 mediciones. Trabajo: 62 veces menos
  posiciones; el coste fijo por vuelta domina en un modelo tan pequeño. Se presenta a Uriel como
  decisión (no se cambia la spec por mi cuenta).
- generate(use_cache) por defecto False en la API (los modelos de mentira de los tests no tienen caché);
  el comando llm.generate usa caché por defecto (BEH-generate-opciones).
- Ficha nueva INF-kv-cache; INF-modelo-transformer v4 y CU-generar-texto v2. 10 fichas, 83 anclas.
- 2026-12-18: Uriel: «ok haz merge y seguimos» → tomado como A (velocidad como riesgo con nombre, ya en la ficha INF-kv-cache) y sí a las 4 preguntas frecuentes (qué se guarda, qué es un bloque, qué son Q/K/V, cómo las usa la palabra nueva) con números reales generados por la fábrica.

## 2026-12-18 — TK-3
- #32 mergeado, #28 cerrado. top-k y top-p: 7 promesas en verde (80 passed, 5 xfailed). --top-k/--top-p en llm.generate.
- Medido: núcleo de top-p 0,9 entre 1 y 1.392 palabras en un cuento; con T=1,5 top-p sigue desordenado (la temperatura iguala antes del filtro).
- CU-generar-texto v3, sellada (10 fichas, 87 anclas).

## 2026-12-18 — TK-4
- #33 mergeado, #29 cerrado. Perplejidad y examen: las 5 promesas en verde (85 passed, 0 pendientes). Comando llm.evaluate.
- Medido en runs/tiny: perplejidad 10.100,8 → 50,0 → 29,3 → 24,6 → 23,6; top-1 0 → 28 %; top-5 0 → 45 %. Entre 7 y 12 s por checkpoint (NFR-eval ≤ 60 s ✔); memoria pico 772 MB.
- top-5 baja 43 % → 42 % entre los pasos 400 y 600: 1 pregunta de 100, ruido (la perplejidad sí baja).
- Ficha nueva CU-evaluar-modelo sellada (11 fichas, 100 anclas). Página docs/visual/evaluar.html.
