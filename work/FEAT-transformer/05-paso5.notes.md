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
