# Piezas — Transformer desde cero

1. **Suite de pruebas y esqueleto**: todas las promesas como tests pendientes.
2. **Capas básicas**: Linear, Embedding, RMSNorm, softmax, SwiGLU.
3. **RoPE y atención**.
4. **Bloque y modelo completo**.
5. **Pérdida y optimizador**: entropía cruzada, AdamW, learning rate, recorte; y la prueba de que aprende (memorizar un lote).
6. **Datos, checkpoints y bucle de entrenamiento**: primera parada, entrenas 15 min en tu CPU.
7. **Generar texto**: parada final, el antes y el después de «Once upon a time».

En serie; cada una usa las anteriores. Todo lo de la especificación tiene su pieza.
