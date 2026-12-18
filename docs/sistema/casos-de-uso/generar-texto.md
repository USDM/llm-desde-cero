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

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Cargar el entrenamiento | `src/llm/generate.py:37` | [abrir](../../../src/llm/generate.py#L37) |
| <a id="ref-2"></a>2 | La ventana | `src/llm/model/generation.py:63` | [abrir](../../../src/llm/model/generation.py#L63) |
| <a id="ref-3"></a>3 | Temperatura y porcentajes | `src/llm/model/generation.py:35` | [abrir](../../../src/llm/model/generation.py#L35) |
| <a id="ref-4"></a>4 | Lanzar el azar | `src/llm/model/generation.py:38` | [abrir](../../../src/llm/model/generation.py#L38) |
| <a id="ref-5"></a>5 | Parar en el fin de cuento | `src/llm/model/generation.py:68` | [abrir](../../../src/llm/model/generation.py#L68) |
| <a id="ref-6"></a>6 | Caché por defecto | `src/llm/generate.py:54` | [abrir](../../../src/llm/generate.py#L54) |
