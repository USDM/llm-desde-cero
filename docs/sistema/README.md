# Sistema — mapa de piezas

llm-desde-cero es un modelo de lenguaje construido pieza a pieza para aprender
cómo funciona por dentro. La primera pieza es el tokenizador, que convierte texto en números.

## Qué leer según lo que necesites

| Si querés… | Leé |
| --- | --- |
| Entender cómo aprende el tokenizador qué trozos fusionar | [Entrenar el tokenizador](casos-de-uso/entrenar-tokenizador.md) |
| Convertir una frase en números y de vuelta | [Tokenizar texto](casos-de-uso/tokenizar-texto.md) |
| Qué hay en vocab.json y merges.txt y por qué se ve «Ġ» | [Formato del tokenizador](infraestructura/formato-tokenizador.md) |
| Cómo está hecho el modelo y qué decisiones lleva cada capa | [Modelo Transformer](infraestructura/modelo-transformer.md) |
| Cómo aprende el modelo: pérdida, AdamW, learning rate y recorte | [Optimización](infraestructura/optimizacion.md) |
| Convertir los cuentos en números para entrenar | [Preparar los datos](casos-de-uso/preparar-datos.md) |
| Entrenar, medir, guardar y retomar | [Entrenar el modelo](casos-de-uso/entrenar-modelo.md) |
| Qué hay dentro del progreso guardado | [Checkpoints](infraestructura/checkpoint.md) |
| Que el modelo escriba a partir de un comienzo | [Generar texto](casos-de-uso/generar-texto.md) |
| Por qué generar ahora es más rápido (memoria de claves y valores) | [KV cache](infraestructura/kv-cache.md) |
| Medir con números cuánto mejoró el modelo (perplejidad y examen) | [Evaluar el modelo](casos-de-uso/evaluar-modelo.md) |
| Calcular en la CPU o en la GPU, en 32 o en 16 bits | [Dispositivo y precisión](infraestructura/dispositivo.md) |
| Poner varios entrenamientos en una tabla y elegir el mejor | [Comparar entrenamientos](casos-de-uso/comparar-entrenamientos.md) |
