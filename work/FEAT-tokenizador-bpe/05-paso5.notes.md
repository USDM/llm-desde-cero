# Acta — Paso 5 (construir) FEAT-tokenizador-bpe

## 2026-12-16
- Modalidad: **5 · automático + ahorro (un ticket)**, inferida de la forma de trabajo pactada
  (Claude abre PR, Uriel revisa y mergea; ya eligió «ahorro» en pasos 2–4). Corregible.
- Issues: FEAT #2 · TK-1 #3 · TK-2 #4 · TK-3 #5.
- Plan 5.2 de TK-1 como comentario con checklist en #3; **sin sub-issues por paso**
  (ruido en un repo de aprendizaje) — avisado a Uriel.
- Paso 7: no (plan v1, rigor 1).
- TK-1 → PR #6: 2 passed, 24 xfailed. Datos descargados (22.502.601 bytes).

## 2026-12-17 — TK-2
- Uriel: «haz el merge y continuamos» → #6 mergeado, #3 cerrado.
- Ficha CU-entrenar-tokenizador: promesa en el primer commit; mapa, sello y validador en verde al cierre.
- Medido: TinyStories valid, 10.000 → 19 s, 98 MB pico (límites: 5 min, 4 GB). 13.111 palabras únicas.
  Versión de libro: 4,5 s / 100 fusiones (~7 min estimado para todas) vs 0,38 s incremental; iguales.
- 12 passed, 14 xfailed.

## 2026-12-17 — TK-3
- Uriel: «haz merge de la pr y vamos con lo que sigue». El merge de #7 por API devolvía 500
  (GitHub); se mergeó en local con --no-ff y se empujó a main (PR #7 queda merged=true).
  Incidente: un comando borró la rama remota de TK-2 antes del merge y cerró #7; se restauró
  desde la copia local y se reabrió. Sin pérdida.
- Se dejó de versionar __pycache__ (se había colado en TK-1/TK-2).
- Fichas: CU-tokenizar-texto, INF-formato-tokenizador nuevas; CU-entrenar-tokenizador v2 (comando train).
- train_bpe/learn_merges ganan `on_progress` (opcional) para el avance del comando.
- Medido: comando train TinyStories 10k → 16,3 s, 99 MB. 26 passed (igual que tiktoken con GPT-2).
- Parada completa: docs/partial_test/tokenizador-bpe.md.

## 2026-12-17 — Cierre de construcción
- #8 mergeado (API REST) a petición de Uriel; #5 cerrado.
- Validar: Paso 7 no (plan); suite y fichas en verde en main; fábricas re-ejecutadas = recorridos.
- Entregar: certificación en 11-certificacion.md, pendiente de firma.
