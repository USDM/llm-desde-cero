# Especificación — Transformer desde cero

Modalidad: automático + ahorro · Rigor 1 (repo de aprendizaje) · Sin IA de producto.

## A.1 — Qué verás y harás

**Tres comandos:**

1. **Preparar los datos.** Convierte TinyStories en números una sola vez y lo separa en
   entrenamiento (95 %) y validación (5 %), por cuentos completos.
2. **Entrenar.** Cada 10 pasos ves la pérdida, el learning rate y la velocidad; cada 100, la
   pérdida con cuentos que el modelo no ha visto (validación). Guarda su estado al empezar,
   cada 200 pasos y al final, y se puede retomar donde se quedó.
3. **Generar.** Le das «Once upon a time» y continúa el cuento. Con `--step 0` usa el modelo
   **sin entrenar**, para comparar el antes y el después.

**El modelo por defecto** (diminuto, para tu CPU): vocabulario de 10.000 (nuestro
tokenizador), contexto de 128 tokens, vectores de 128 números, 4 bloques, 4 cabezas de
atención. Unos **3,4 millones de parámetros**.

**Reglas que verás cumplirse:**
- **Causal:** para predecir una posición solo mira las anteriores, nunca el futuro.
- **Todo nuestro:** el modelo, la pérdida y el optimizador no usan las piezas hechas de
  PyTorch; esas solo aparecen en los tests, para compararnos.
- **Estilo Llama:** normalizar antes de cada parte (RMSNorm), posición por rotación (RoPE),
  SwiGLU y sin sesgos.
- **La pérdida empieza cerca de 9,2** (= ln 10.000: adivinar al azar entre 10.000 piezas) y
  debe bajar.
- **AdamW** como el de PyTorch; learning rate que sube al principio y baja en coseno;
  gradientes recortados si se disparan.
- **Reproducible:** la misma semilla da los mismos números, y parar y retomar da exactamente
  lo mismo que no parar.
- **Generar:** temperatura 0 = siempre la palabra más probable; más alta = más variedad.

**Errores:** datos o tokenizador que no existen, pérdida que se vuelve NaN (para y guarda),
texto más largo que el contexto, cabezas que no dividen el tamaño del vector.

## A.2 — Intención y dominio

Fiel a la necesidad v1: todo desde cero como en CS336, entrena en tu CPU y escribe. Nada
amplía el alcance.

## A.3 — Factibilidad

- El tokenizador está listo y es rápido. Del modelo no hay nada: todo es nuevo.
- PyTorch 2.16 (CPU, 4 hilos) trae las versiones oficiales que usaremos como referencia en
  los tests. No hace falta instalar nada.
- **Medido en tu CPU:** 183 GFLOP/s → **≈ 1,1 s por paso** de 32 cuentos × 128 tokens → unos
  **800 pasos en 15 minutos** (≈ 3,3 millones de tokens).
- TinyStories valid son unos 5,4 millones de tokens: suficiente.

## A.4 — Diseño

- `model/layers.py`: Linear, Embedding, RMSNorm, SwiGLU, softmax.
- `model/attention.py`: RoPE, atención y atención multi-cabeza.
- `model/transformer.py`: bloque, modelo completo y su configuración.
- `training/`: pérdida, AdamW + programa de LR + recorte, datos y lotes, checkpoints.
- Comandos `llm.data`, `llm.train`, `llm.generate`.

Decisiones: pesos iniciales como en CS336; RMSNorm calcula en precisión completa; softmax y
pérdida nunca exponencian números grandes; RoPE precalcula sus senos y cosenos; los tokens se
guardan en 2 bytes cada uno y se leen sin cargarlos enteros en memoria; el generador de
lotes tiene su propio estado guardado en el checkpoint; los checkpoints se cargan sin
ejecutar código. Cada función documenta la **forma** de sus tensores.

## A.5 — Límites

- En **15 min** de CPU la pérdida de validación baja de ≈ 9,2 a **menos de 5,0**.
- Memoria **≤ 4 GB**. Preparar datos **≤ 1 min**. Tests **≤ 90 s**.

## A.6 — Cómo sabremos que está hecho

- Cada pieza (Linear, Embedding, RMSNorm, softmax, atención, SwiGLU) da **lo mismo que la
  oficial** de PyTorch con los mismos pesos.
- RoPE conserva la longitud de los vectores y hace que la atención dependa solo de la
  **distancia** entre palabras.
- Cambiar la última palabra **no cambia** las predicciones anteriores.
- Formas y número de parámetros correctos.
- Pérdida = la oficial, también con números enormes sin romperse.
- Tras 10 pasos, nuestro AdamW deja **los mismos pesos** que el de PyTorch.
- LR y recorte coinciden con lo calculado a mano / con PyTorch.
- **Prueba de que aprende:** un modelo minúsculo memoriza un lote (pérdida < 0,5).
- **Retomar** da exactamente lo mismo que no parar.
- Errores con mensaje claro, y un test que vigila que no se cuele ninguna pieza hecha de PyTorch.
- **A mano:** 15 min en tu CPU con la pérdida por debajo de 5,0, y el antes/después de
  «Once upon a time» pegado en el PR.

Hecho = todo eso, cada PR con su recorrido (la fábrica pasa por todas sus funciones y
enseña la **forma de los tensores** en cada estación) y fichas en verde.

Fuera: KV cache y muestreo avanzado (fase 4); GPU y búsqueda de hiperparámetros (fase 3);
compartir pesos entre la entrada y la salida.

## A.7 — Puntos débiles

- «Menos de 5,0 en 15 min» es una estimación. Si no se cumple, lo medimos y lo decidimos
  contigo (más minutos o modelo más pequeño) antes de tocar el criterio.
- Entrenamiento y validación salen del mismo fichero: se separan por cuentos completos; los
  cuentos duplicados se aceptan (la deduplicación es de la fase 5).
- AdamW frente a PyTorch puede diferir en la séptima cifra decimal: tolerancia 1e-6.
- El test que vigila atajos solo mira código, no comentarios.
- Generar sin KV cache es lento para textos largos: con 100 palabras son segundos.

## A.8 — Firma

Firmado por Uriel el 2026-12-17 (intención, dominio e ingeniería). Congelada v1.
