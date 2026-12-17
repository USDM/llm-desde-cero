# Acta — Paso 2 (especificar) FEAT-transformer

## 2026-12-17
- Need v1 congelada. hito.especificar → module_spec_draft.
- Modalidad: automático + ahorro (ofrecida al cerrar la Need «mantengo la de la fase 1»; Uriel firmó sin objetar). Corregible con «para».
- Rigor 1; sin revisión de capa.
- Medido para A.3/A.5: matmul 183 GFLOP/s → ≈ 1,1 s/paso (32×128 tokens, 3,4 M parámetros).
- Recomendadas aplicadas: config diminuta (128/4/4/384, ctx 128); split 95/5 por cuentos del
  fichero valid; tokens uint16 + memmap; checkpoints con weights_only; test anti-atajos;
  AdamW comparado con torch (1e-6); sobreajuste de un lote como prueba de aprendizaje;
  retomar = no parar; antes/después de generar en el PR.
- Red-team rápido: 5 hallazgos (RT-1 con plan de decisión humana; resto aplicados/aceptados).
- Siguiente: A.8, firma.

## 2026-12-17 — Firma
- Uriel: «firmo» → Module Spec congelada en specs/FEAT-transformer/02b-module-v1.*
