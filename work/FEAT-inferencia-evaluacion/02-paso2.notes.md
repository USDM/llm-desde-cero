# Acta — Paso 2 FEAT-inferencia-evaluacion
## 2026-12-18
- Modalidad automático + ahorro (la de las fases 1 y 2). Rigor 1.
- Medido: 55 tokens/s sin caché; perplejidad 22,9 (paso 702, 200 ventanas); evaluación completa ~206 s/checkpoint → 512 ventanas en lotes.
- Recomendadas aplicadas (caché tras RoPE, prefill, filtros a mano, examen determinista de 100 preguntas). Red-team rápido: 4 hallazgos.
- Siguiente: firma.

## 2026-12-18 — Firma
- Uriel: «firmo» → specs/FEAT-inferencia-evaluacion/02b-module-v1.*
