# Acta — Paso 5 (construir) FEAT-entrenamiento-gpu

## 2026-12-18 — TK-1
- Modalidad: automático + ahorro, un ticket. Issues: FEAT #38 · TK-1…6 = #39…#44.
- Esqueleto solo en archivos nuevos (device.py, compare.py): no toca piezas ancladas (lección del PR #31).
- Pérdidas de referencia de 10 pasos en CPU apuntadas con el código de antes (AC-cpu-identico) y copia literal del recorte de antes (AC-clip): 2 guardias en verde.
- 15 promesas en xfail estricto (API: solo NotImplementedError o TypeError).
- Vigilante ampliado a device.py y compare.py. 90 passed, 15 xfailed.
- Página fase3-promesas.html: GPU, bf16 bit a bit, menos esperas, coste de la ley de escala con 6·N·T.

## 2026-12-18 — TK-2
- Uriel: «continúa hasta terminar… siéntete libre de ir haciendo la PR, mergear y así» → autoriza a Claude a mergear los PRs de código de GPU (TK-2…TK-4). Los PRs 5 y 6 necesitan que Uriel alquile.
- device.py (pick_device, pick_precision, model_device, autocast); train con --device/--precision/--compile y flags de tamaño; modelo movido antes de AdamW; pérdida en 32 bits; recorte sin esperas (sumas en float64 → idéntico); read_checkpoint con map_location="cpu"; generate/evaluate en el device del modelo; perplexity(window=) y --window.
- 9 promesas de TK-2 en verde; guardia AC-cpu-identico exacta. 99 passed, 6 xfailed.
- Medido en CPU: bf16 a ≤ 0,0006 de fp32 en 10 pasos; esta CPU (EPYC Zen 4, avx512_bf16) hace bf16 ~7× más rápido hacia delante.
- Fichas: INF-dispositivo nueva; CU-entrenar-modelo v2, INF-optimizacion v2, INF-checkpoint v2, CU-generar-texto v4, CU-evaluar-modelo v2.
- Aviso: modelos de prueba sin parámetros → model_device devuelve CPU (si no, StopIteration).
