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

Todavía no hay atención: cada posición se procesa sola, sin mirar a las demás. [[7]](#ref-7)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Lista de piezas prohibidas | `tests/test_sin_atajos.py:14` | [abrir](../../../tests/test_sin_atajos.py#L14) |
| <a id="ref-2"></a>2 | Desviación de los pesos de Linear | `src/llm/model/layers.py:37` | [abrir](../../../src/llm/model/layers.py#L37) |
| <a id="ref-3"></a>3 | Rellenar al azar recortado | `src/llm/model/layers.py:23` | [abrir](../../../src/llm/model/layers.py#L23) |
| <a id="ref-4"></a>4 | Multiplicación sin sesgo | `src/llm/model/layers.py:42` | [abrir](../../../src/llm/model/layers.py#L42) |
| <a id="ref-5"></a>5 | Normalizar en precisión completa | `src/llm/model/layers.py:74` | [abrir](../../../src/llm/model/layers.py#L74) |
| <a id="ref-6"></a>6 | Restar el máximo | `src/llm/model/layers.py:87` | [abrir](../../../src/llm/model/layers.py#L87) |
| <a id="ref-7"></a>7 | Capa de proceso por posición | `src/llm/model/layers.py:98` | [abrir](../../../src/llm/model/layers.py#L98) |
