# Acta — Paso 2 FEAT-entrenamiento-gpu
## 2026-12-18
- Modalidad automático + ahorro (la de las fases anteriores). Rigor 1 con tope de gasto (NFR-coste).
- A.3: medido/visto en el código: buffers de RoPE y KVCache ya siguen al device; clip con un .item() por tensor; checkpoints sin map_location; ModelConfig fijo en train.py. bf16 funciona en CPU (torch 2.16).
- Recomendadas aplicadas: device.py único, AdamW tras mover, autocast bf16 con pérdida en 32 bits, clip sin esperas, contexto 256 comparado a 128, 4 tamaños (XS/S/M/L), barrido sobre S, resultados/ versionado sin .pt.
- Validación común: el val.npy de siempre (los últimos cuentos del fichero de validación, que runs/tiny tampoco usó para aprender). Hallazgo de diseño: usar el fichero oficial de validación entero habría sido injusto, porque runs/tiny entrenó con su 95 %.
- Red-team rápido: 5 hallazgos (apagar, tolerancia GPU/CPU, duplicados, sin bf16, perder resultados).
- Siguiente: firma.

## 2026-12-18 — Firma
- Uriel: «firmo» → specs/FEAT-entrenamiento-gpu/02b-module-v1.*
