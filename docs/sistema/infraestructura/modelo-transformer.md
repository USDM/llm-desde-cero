# Modelo Transformer (estilo Llama, escrito desde cero)

> Fuente: [modelo-transformer.yaml](./modelo-transformer.yaml). Si algo no cuadra, manda el YAML.

Las piezas del modelo de lenguaje, escritas por nosotros sin usar las versiones hechas de
PyTorch; un test vigila que no se cuele ninguna. [[1]](#ref-1)

Hoy están las **capas básicas**. Empiezan con pesos al azar de tamaño controlado: ni tan
grandes que las cuentas se disparen capa tras capa ni tan pequeños que se apaguen, y
recortados para que ninguno empiece extremo. [[2]](#ref-2) Para rellenarlos se usa una
utilidad de PyTorch, porque eso no es parte de lo que queremos aprender. [[3]](#ref-3) Las
multiplicaciones no llevan sesgo, como en Llama. [[4]](#ref-4)

La normalización calcula siempre en precisión completa, aunque le lleguen números de menor
precisión, para no perder exactitud al elevar al cuadrado. [[5]](#ref-5) Convertir
puntuaciones en probabilidades resta primero la mayor, así los números enormes no se
desbordan y el resultado es el mismo. [[6]](#ref-6)

Encima de esas capas está la **atención**, la pieza que deja que cada palabra mire a las
anteriores. Para que sepa a qué distancia está cada una, sus consultas y claves se **giran**
un ángulo que crece con la posición, con varias velocidades de giro: las rápidas distinguen
distancias cortas y las lentas, largas. [[8]](#ref-8) Esos giros se calculan una sola vez al
crear la pieza, porque siempre son los mismos. [[9]](#ref-9) Las puntuaciones se dividen por la
raíz del tamaño de cada cabeza, para que no crezcan tanto que la atención se vuelva todo o
nada. [[10]](#ref-10) Las posiciones futuras reciben una puntuación de menos infinito, que tras
convertirlas en probabilidades vale exactamente cero: nadie mira el futuro. [[11]](#ref-11) El
vector se reparte en varias cabezas, cada una con su trozo, y las formas se escriben como
texto legible. [[12]](#ref-12)

Las piezas se conectan en **bloques**: cada bloque normaliza, deja mirar a las anteriores y
**suma** esa corrección al vector que entró; después normaliza, procesa y vuelve a **sumar**.
Así ninguna pieza borra lo que ya había, y se pueden apilar bloques sin perder información.
[[13]](#ref-13) Todos los bloques comparten la misma tabla de giros. [[14]](#ref-14) Si la frase
es más larga que el contexto, el modelo avisa con un error claro. [[15]](#ref-15)

Al generar, el modelo puede recibir una caché con lo ya calculado y procesar solo las palabras
nuevas ([KV cache](kv-cache.md)); si lo guardado más lo nuevo no cabe en el contexto, avisa con un
error claro. [[7]](#ref-7)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Lista de piezas prohibidas | `tests/test_sin_atajos.py:15` | [abrir](../../../tests/test_sin_atajos.py#L15) |
| <a id="ref-2"></a>2 | Desviación de los pesos de Linear | `src/llm/model/layers.py:37` | [abrir](../../../src/llm/model/layers.py#L37) |
| <a id="ref-3"></a>3 | Rellenar al azar recortado | `src/llm/model/layers.py:23` | [abrir](../../../src/llm/model/layers.py#L23) |
| <a id="ref-4"></a>4 | Multiplicación sin sesgo | `src/llm/model/layers.py:42` | [abrir](../../../src/llm/model/layers.py#L42) |
| <a id="ref-5"></a>5 | Normalizar en precisión completa | `src/llm/model/layers.py:74` | [abrir](../../../src/llm/model/layers.py#L74) |
| <a id="ref-6"></a>6 | Restar el máximo | `src/llm/model/layers.py:87` | [abrir](../../../src/llm/model/layers.py#L87) |
| <a id="ref-7"></a>7 | Error si con la caché no cabe | `src/llm/model/transformer.py:98` | [abrir](../../../src/llm/model/transformer.py#L98) |
| <a id="ref-8"></a>8 | Velocidades de giro de RoPE | `src/llm/model/attention.py:29` | [abrir](../../../src/llm/model/attention.py#L29) |
| <a id="ref-9"></a>9 | Giros calculados una vez | `src/llm/model/attention.py:34` | [abrir](../../../src/llm/model/attention.py#L34) |
| <a id="ref-10"></a>10 | Dividir por la raíz | `src/llm/model/attention.py:62` | [abrir](../../../src/llm/model/attention.py#L62) |
| <a id="ref-11"></a>11 | Máscara: el futuro a −∞ | `src/llm/model/attention.py:65` | [abrir](../../../src/llm/model/attention.py#L65) |
| <a id="ref-12"></a>12 | Repartir en cabezas | `src/llm/model/attention.py:140` | [abrir](../../../src/llm/model/attention.py#L140) |
| <a id="ref-13"></a>13 | Bloque: sumar la corrección | `src/llm/model/transformer.py:70` | [abrir](../../../src/llm/model/transformer.py#L70) |
| <a id="ref-14"></a>14 | Una tabla de giros para todos | `src/llm/model/transformer.py:87` | [abrir](../../../src/llm/model/transformer.py#L87) |
| <a id="ref-15"></a>15 | Error si no cabe en el contexto | `src/llm/model/transformer.py:95` | [abrir](../../../src/llm/model/transformer.py#L95) |
