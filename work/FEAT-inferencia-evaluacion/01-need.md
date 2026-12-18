# Need — Inferencia rápida y evaluación

**Problema.** El modelo escribe, pero lento (recalcula todo el texto en cada palabra), elige solo
con temperatura y su calidad solo se conoce por una pérdida y leyendo a ojo.

**Para quién.** Uriel (página visual por PR) y la fase 3, que comparará y usará modelos más grandes.

**Entra.** KV cache (mismo texto, más rápido y medido), top-k y top-p, perplejidad por checkpoint,
página visual + recorrido + fichas.

**Fuera.** Entrenar (fase 3), benchmarks de modelos grandes, juez con otro modelo, optimizaciones de producción.

**Éxito.** Mismo cuento con y sin caché, varias veces más rápido; ver qué deja fuera top-k y top-p;
una perplejidad por checkpoint que baja cuanto más entrenó, y saber explicarla.

**Abierto.** Qué más cuenta como evaluar además de la perplejidad (Q-evaluacion).
