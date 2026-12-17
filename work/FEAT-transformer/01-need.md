# Need — Transformer desde cero

**Problema.** Los números del tokenizador todavía no significan nada: no hay modelo que
aprenda de ellos ni prediga la palabra siguiente. Queremos entender cómo lo hace un
Transformer moderno construyéndolo pieza a pieza.

**Para quién.** Uriel (aprende revisando cada PR) y las fases 3 y 4.

**Entra.** Embeddings, RMSNorm, RoPE, atención causal multi-cabeza, SwiGLU, bloque y modelo;
pérdida y AdamW con su programa de learning rate; bucle de entrenamiento con checkpoints; un
entrenamiento diminuto en CPU; recorrido en cada PR.

**Fuera.** GPU y búsqueda de hiperparámetros (fase 3), inferencia rápida y evaluación
(fase 4), kernels, MoE y paralelismo (fase 7).

**Éxito.** Entrenas en tu CPU con un trozo de TinyStories, ves bajar la pérdida en minutos y
sabes explicar qué hace cada pieza con los números que entran.

**Abierto.** Hasta dónde «desde cero» (Q-desde-cero) y si el éxito incluye ver texto escrito
por el modelo (Q-ver-texto).
