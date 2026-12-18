# Need — Inferencia rápida y evaluación

**Problema.** El modelo escribe, pero lento (recalcula todo el texto en cada palabra), elige solo
con temperatura y su calidad solo se conoce por una pérdida y leyendo a ojo.

**Para quién.** Uriel (página visual por PR) y la fase 3, que comparará y usará modelos más grandes.

**Entra.** KV cache (mismo texto, más rápido y medido), top-k y top-p, perplejidad y un examen de
completar la última palabra por checkpoint, página visual + recorrido + fichas.

**Fuera.** Entrenar (fase 3), benchmarks de modelos grandes, juez con otro modelo, optimizaciones de producción.

**Éxito.** Mismo texto con y sin caché hasta llenar el contexto (≈ 120 tokens), varias veces más
rápido; ver qué deja fuera top-k y top-p; perplejidad y aciertos del examen que mejoran cuanto más
entrenó el modelo, y saber explicarlos.

**Decidido.** Evaluar = perplejidad + examen propio (Q-evaluacion = A).

**Estado.** Congelada (v1), 2026-12-18.
