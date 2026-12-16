# Acta — Paso 2 (especificar) FEAT-tokenizador-bpe

## 2026-12-16 — Apertura

- Need v1 congelada. hito.especificar → module_spec_draft.
- Pendiente: elegir modalidad.

## 2026-12-16 — Modalidad y capas

- Uriel eligió **3 · automático + ahorro** (recomendada).
- Rigor propuesto **1** (aprendizaje, sin producción ni datos personales); aplicado por modo automático.
- Revisión de capa: no se lanza (rigor 1, modo ahorro).
- A.1–A.7 redactadas aplicando las recomendadas:
  - Formato de guardado: GPT-2 (vocab.json + merges.txt) frente a JSON propio o pickle — legible y comparable.
  - Entrenamiento incremental + versión ingenua de referencia (comprobadas iguales en test).
  - Empate: mayor lexicográfico de bytes (convención CS336). Ejemplo de juguete verificado:
    s+t, e+st, o+w, l+ow, w+est, n+e.
  - Código en paquete `llm.tokenizer` (bpe.py, tokenizer.py, __main__.py).
  - encode_iterable y multiproceso → fase 3.
- Red-team rápido: 5 hallazgos (2 aplicados, 1 sin cambio, 2 riesgos aceptados).
- Siguiente: A.8, firma humana.
