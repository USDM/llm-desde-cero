# Plan de entregas — Transformer desde cero

| # | PR | Qué verás | Parada |
|---|---|---|---|
| 1 | Suite de pruebas | Todas las promesas como tests pendientes | — |
| 2 | Capas básicas | Linear, Embedding, RMSNorm, softmax, SwiGLU = las oficiales | — |
| 3 | RoPE y atención | Cómo cada palabra mira a las anteriores | — |
| 4 | Modelo completo | Números → predicción en cada posición | — |
| 5 | Pérdida y AdamW | El modelo mide su error y se corrige; memoriza un lote | — |
| 6 | Datos y entrenamiento | Entrenas 15 min en tu CPU y ves bajar la pérdida | 🔸 parcial |
| 7 | Generar | El antes y el después de «Once upon a time» | 🎯 completa |

Cada PR: Issue, recorrido (todas sus funciones, con la forma de los tensores en cada
estación), fichas y tests. Sin revisión adversaria aparte (rigor 1).
