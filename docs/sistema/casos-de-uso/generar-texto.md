# Generar texto

> Fuente: [generar-texto.yaml](./generar-texto.yaml). Si algo no cuadra, manda el YAML.

Se le da un comienzo y el modelo escribe el resto palabra a palabra: puntúa todas las palabras posibles, las convierte en porcentajes, elige una al azar respetando esos porcentajes, la añade y repite.

## El viaje de una petición

0. Por defecto, el comando escribe con caché: más rápido y con el mismo texto que sin ella (se puede comparar con la opción de no usarla). [[6]](#ref-6)
1. El comando carga el entrenamiento pedido: el último progreso guardado o, si se pide, el del paso 0 (sin entrenar), para comparar. [[1]](#ref-1)
2. En cada vuelta el modelo solo ve los últimos tokens que caben en su ventana. [[2]](#ref-2)
3. Las puntuaciones de la última posición se dividen por la temperatura y se convierten en porcentajes: con temperatura baja la favorita se lo lleva casi todo; con alta, los porcentajes se igualan. [[3]](#ref-3)
4. Se lanza un número al azar entre 0 y 1 y gana la palabra en cuyo tramo cae; con la misma semilla sale siempre el mismo texto. [[4]](#ref-4)
5. Si la palabra elegida es la marca de fin de cuento, para. [[5]](#ref-5)

Medido: con la misma semilla, el modelo sin entrenar escribe palabras al azar y el entrenado 15 minutos escribe «there was a little girl named Amy. Lily loved to play with her friends in the park…».

7. Antes de lanzar el azar, y después de la temperatura, se pueden quitar palabras improbables. [[7]](#ref-7)
8. Con top-k quedan solo las k con más puntuación. [[8]](#ref-8)
9. Con top-p quedan las mejores hasta sumar p: pocas si el modelo está seguro, muchas si duda. [[9]](#ref-9)
10. Valores sin sentido (k menor que 1, p fuera de 0–1) dan un error claro. [[10]](#ref-10)

Si hay GPU, el modelo se pone en ella: los tokens viajan allí y las puntuaciones vuelven a la CPU para elegir, así que el texto es el mismo en cualquier dispositivo. [[11]](#ref-11)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Cargar el entrenamiento | `src/llm/generate.py:39` | [abrir](../../../src/llm/generate.py#L39) |
| <a id="ref-2"></a>2 | La ventana | `src/llm/model/generation.py:86` | [abrir](../../../src/llm/model/generation.py#L86) |
| <a id="ref-3"></a>3 | Temperatura y porcentajes | `src/llm/model/generation.py:57` | [abrir](../../../src/llm/model/generation.py#L57) |
| <a id="ref-4"></a>4 | Lanzar el azar | `src/llm/model/generation.py:60` | [abrir](../../../src/llm/model/generation.py#L60) |
| <a id="ref-5"></a>5 | Parar en el fin de cuento | `src/llm/model/generation.py:91` | [abrir](../../../src/llm/model/generation.py#L91) |
| <a id="ref-6"></a>6 | Caché por defecto | `src/llm/generate.py:57` | [abrir](../../../src/llm/generate.py#L57) |
| <a id="ref-7"></a>7 | Aplicar los filtros | `src/llm/model/generation.py:56` | [abrir](../../../src/llm/model/generation.py#L56) |
| <a id="ref-8"></a>8 | top-k | `src/llm/model/generation.py:27` | [abrir](../../../src/llm/model/generation.py#L27) |
| <a id="ref-9"></a>9 | top-p | `src/llm/model/generation.py:34` | [abrir](../../../src/llm/model/generation.py#L34) |
| <a id="ref-10"></a>10 | Error de top-p | `src/llm/model/generation.py:24` | [abrir](../../../src/llm/model/generation.py#L24) |
| <a id="ref-11"></a>11 | Ida y vuelta a la GPU | `src/llm/model/generation.py:87` | [abrir](../../../src/llm/model/generation.py#L87) |
