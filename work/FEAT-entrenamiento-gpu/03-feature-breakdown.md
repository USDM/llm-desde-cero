# Feature Breakdown — Primer entrenamiento real en GPU

1. **Suite de pruebas.** Las promesas se escriben como tests pendientes y se apuntan las pérdidas de hoy, para poder comprobar que en CPU nada cambia.
2. **El código corre en GPU.** Dispositivo, bf16, recorte sin esperas, checkpoints portables y tamaño del modelo con flags.
3. **Datos completos.** Descarga del fichero completo, preparación en paralelo y validación común.
4. **Herramientas.** Prueba de humo, barrido, `llm.compare` y la guía, ensayados en CPU con modelos diminutos.
5. **Barrido y ley de escala**, ya en la GPU.
6. **Modelo final**, en la GPU.

Orden: las piezas 1–4 se hacen en casa, sin gastar nada. Después se alquila una sola vez para las piezas 5 y 6.
