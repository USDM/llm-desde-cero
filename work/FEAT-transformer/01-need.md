# Need — Transformer desde cero

**Problema.** Los números del tokenizador todavía no significan nada: no hay modelo que
aprenda de ellos ni prediga la palabra siguiente. Queremos entender cómo lo hace un
Transformer moderno construyéndolo pieza a pieza.

**Para quién.** Uriel (aprende revisando cada PR) y las fases 3 y 4.

**Entra.** Todo escrito por nosotros (PyTorch solo pone tensores y gradientes), con tests
contra las versiones oficiales: Linear, Embedding, RMSNorm, RoPE, atención causal multi-cabeza, SwiGLU, bloque y modelo;
pérdida y AdamW con su programa de learning rate; bucle de entrenamiento con checkpoints; un
entrenamiento diminuto en CPU; generación de texto sencilla; recorrido en cada PR.

**Fuera.** GPU y búsqueda de hiperparámetros (fase 3), inferencia rápida y evaluación
(fase 4), kernels, MoE y paralelismo (fase 7).

**Éxito.** Entrenas en tu CPU con un trozo de TinyStories, ves bajar la pérdida en minutos, le
das «Once upon a time» y continúa la historia, y sabes explicar qué hace cada pieza con los números que entran.

**Decidido.** Todo desde cero como en CS336 (Q-desde-cero = A) y el éxito incluye ver al
modelo escribir (Q-ver-texto = A).

**Estado.** Congelada (v1), 2026-12-17.
