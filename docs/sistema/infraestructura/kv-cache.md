# KV cache (memoria de claves y valores)

> Fuente: [kv-cache.yaml](./kv-cache.yaml). Si algo no cuadra, manda el YAML.

Al escribir, cada palabra nueva necesita las claves y los valores de todas las anteriores. En vez de recalcularlos en cada vuelta, se guardan en una memoria, una por bloque, y en cada vuelta solo se calcula la palabra nueva.

Lo que se guarda son las claves ya giradas, porque su giro no cambia. [[1]](#ref-1) La palabra nueva toma la posición siguiente a las guardadas. [[2]](#ref-2) Puede mirar todas las guardadas y a sí misma, nunca el futuro: la misma regla de siempre. [[3]](#ref-3) El espacio se reserva una sola vez y cada vuelta escribe su fila en su sitio; copiar las tablas enteras en cada vuelta se comía casi toda la ganancia. [[4]](#ref-4) La memoria solo vive mientras se escribe un texto. [[5]](#ref-5)

**Límites.** Solo ayuda mientras el texto cabe en la ventana de 128 tokens; al pasarla, cada vuelta recalcula como antes, para que el texto siga siendo idéntico. [[6]](#ref-6) Con un modelo tan pequeño, el coste fijo de cada vuelta pesa mucho: procesa 62 veces menos posiciones, pero en esta máquina compartida va entre 2 y 3,8 veces más rápido. [[7]](#ref-7)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Guardar las claves giradas | `src/llm/model/attention.py:151` | [abrir](../../../src/llm/model/attention.py#L151) |
| <a id="ref-2"></a>2 | Posición a partir de la caché | `src/llm/model/attention.py:134` | [abrir](../../../src/llm/model/attention.py#L134) |
| <a id="ref-3"></a>3 | Máscara con la parte guardada | `src/llm/model/attention.py:155` | [abrir](../../../src/llm/model/attention.py#L155) |
| <a id="ref-4"></a>4 | Escribir la fila en su sitio | `src/llm/model/attention.py:106` | [abrir](../../../src/llm/model/attention.py#L106) |
| <a id="ref-5"></a>5 | Una caché por bloque | `src/llm/model/transformer.py:36` | [abrir](../../../src/llm/model/transformer.py#L36) |
| <a id="ref-6"></a>6 | Al pasar la ventana, sin caché | `src/llm/model/generation.py:125` | [abrir](../../../src/llm/model/generation.py#L125) |
| <a id="ref-7"></a>7 | Solo la palabra nueva | `src/llm/model/generation.py:123` | [abrir](../../../src/llm/model/generation.py#L123) |
