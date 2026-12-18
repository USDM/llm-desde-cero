# Acta — Paso 5 (construir) FEAT-entrenamiento-gpu

## 2026-12-18 — TK-1
- Modalidad: automático + ahorro, un ticket. Issues: FEAT #38 · TK-1…6 = #39…#44.
- Esqueleto solo en archivos nuevos (device.py, compare.py): no toca piezas ancladas (lección del PR #31).
- Pérdidas de referencia de 10 pasos en CPU apuntadas con el código de antes (AC-cpu-identico) y copia literal del recorte de antes (AC-clip): 2 guardias en verde.
- 15 promesas en xfail estricto (API: solo NotImplementedError o TypeError).
- Vigilante ampliado a device.py y compare.py. 90 passed, 15 xfailed.
- Página fase3-promesas.html: GPU, bf16 bit a bit, menos esperas, coste de la ley de escala con 6·N·T.
