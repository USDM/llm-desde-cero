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

## 2026-12-18 — TK-3
- #46 mergeado por Claude (autorizado), #40 cerrado.
- prepare con --workers (trozos de cuentos enteros, spawn) y --validation-from (todo a entrenamiento; val copiada byte a byte).
- Primera versión: OOM a los 70 s (9,9 GB) por cargar 2,2 GB como str (1,36 M bytes no ASCII → 2 bytes por letra). Arreglado: cada proceso lee su trozo del disco (story_end_offsets + _encode_file_range). Test reforzado: por trozos del disco = codificar todo, token a token.
- Parada parcial hecha por Claude en esta máquina (autorizado): 2.227.753.162 bytes → 541.622.501 tokens en 141 s con 4 procesos, 2,3 GB de pico (NFR-prepare ✔). Con el fichero pequeño, idéntico a la fase 2.
- 103 passed, 2 xfailed. CU-preparar-datos v2.

## 2026-12-18 — TK-4
- #47 mergeado por Claude (autorizado), #41 cerrado.
- llm.compare (summarize_run, --out, --best); scripts/gpu/preparar_maquina.sh (torch CUDA con fallback cu132→cu130→cu126, UV_NO_SYNC=1), prueba_humo.sh, barrido.sh (barrido 4×3 en S + escala XS/S/M/L, topes de minutos, sigue si un lr rompe la pérdida); docs/gpu/guia.md (RunPod con crédito prepago de 10 USD como tope duro; rsync porque el repo es privado; tmux; Terminate).
- Parada completa (ensayo) hecha por Claude en esta máquina: prueba de humo en CPU ✓; barrido+escala en modo ensayo, 10 min, LR=0.003 BATCH=8.
- 105 passed, 0 pendientes (todas las promesas automáticas de la fase 3 en verde). Ficha CU-comparar-entrenamientos nueva.
- Riesgo con nombre: torch 2.16 solo está para cu132 (driver reciente); con un driver viejo se usa torch 2.14.1 (cu130/cu126).
