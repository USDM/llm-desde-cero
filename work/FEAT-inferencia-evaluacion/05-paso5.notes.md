# Acta — Paso 5 (construir) FEAT-inferencia-evaluacion

## 2026-12-18 — TK-1
- Modalidad: automático + ahorro, un ticket. Issues: FEAT #26 · TK-1…4 = #27…#30.
- Esqueleto sin romper nada (generate mantiene use_cache=False hasta TK-2). 16 promesas en xfail estricto.
- Vigilante ampliado a src/llm/evaluation.py. Sin página visual (no transforma datos); el recorrido lo explica.
- 69 passed, 16 xfailed.
- Desviación: el esqueleto cambió firmas de funciones ancladas (atención, modelo, generate) aunque el plan decía «no toca piezas». Detectado por el validador tras el commit; corregido en el mismo PR: reanclar, revisar (cambios aditivos, comportamiento por defecto igual), límite de INF-modelo-transformer actualizado (estaba desfasado desde la fase 2), resellado. Avisado a Uriel.
