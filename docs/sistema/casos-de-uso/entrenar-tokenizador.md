# Entrenar el tokenizador

> Fuente: [entrenar-tokenizador.yaml](./entrenar-tokenizador.yaml). Si algo no cuadra, manda el YAML.

Le das un texto y un tamaño de vocabulario, y el entrenamiento aprende qué trozos de texto
merecen ser una sola pieza. Empieza con los 256 bytes posibles, así que cualquier texto del
mundo se puede escribir desde el primer momento, y va añadiendo piezas nuevas una a una
hasta llegar al tamaño pedido. El resultado es siempre el mismo para el mismo texto.

Con la validación de TinyStories (22 MB) y 10.000 piezas tarda unos 19 segundos y usa
menos de 100 MB de memoria.

## El viaje de una petición

1. Primero comprueba que el tamaño pedido da para los 256 bytes y los tokens especiales;
   si no, avisa con un mensaje que dice cuánto hace falta. [[1]](#ref-1)
2. Lee el texto. Si el fichero no existe o no es texto UTF-8, el error dice cuál. [[2]](#ref-2)
3. Separa los marcadores de fin de documento: nunca se mezclan con el texto vecino. Si uno
   contiene a otro, gana el más largo. [[3]](#ref-3)
4. Corta el resto en palabras como GPT-2, con el espacio pegado delante de cada palabra. [[4]](#ref-4)
5. Cuenta cada palabra distinta una sola vez, con cuántas veces aparece. [[5]](#ref-5)
6. En cada ronda elige el par de piezas vecinas más frecuente; si empatan, gana siempre el
   mismo, comparando sus bytes. [[6]](#ref-6)
7. Al fusionar, solo vuelve a mirar las palabras que contenían ese par; las demás no
   cambian. Por eso es rápido, y da lo mismo que recontarlo todo cada vez. [[7]](#ref-7)
8. Al final monta el vocabulario: primero los bytes, luego los especiales y luego cada
   fusión en el orden en que se aprendió. [[8]](#ref-8)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Comprobación del tamaño | `src/llm/tokenizer/bpe.py:241` | [abrir](../../../src/llm/tokenizer/bpe.py#L241) |
| <a id="ref-2"></a>2 | Lectura del texto | `src/llm/tokenizer/bpe.py:220` | [abrir](../../../src/llm/tokenizer/bpe.py#L220) |
| <a id="ref-3"></a>3 | Separar los especiales | `src/llm/tokenizer/bpe.py:62` | [abrir](../../../src/llm/tokenizer/bpe.py#L62) |
| <a id="ref-4"></a>4 | Regla de corte de GPT-2 | `src/llm/tokenizer/bpe.py:41` | [abrir](../../../src/llm/tokenizer/bpe.py#L41) |
| <a id="ref-5"></a>5 | Contar palabras | `src/llm/tokenizer/bpe.py:81` | [abrir](../../../src/llm/tokenizer/bpe.py#L81) |
| <a id="ref-6"></a>6 | Elegir el par | `src/llm/tokenizer/bpe.py:133` | [abrir](../../../src/llm/tokenizer/bpe.py#L133) |
| <a id="ref-7"></a>7 | Actualizar solo lo afectado | `src/llm/tokenizer/bpe.py:187` | [abrir](../../../src/llm/tokenizer/bpe.py#L187) |
| <a id="ref-8"></a>8 | Montar el vocabulario | `src/llm/tokenizer/bpe.py:210` | [abrir](../../../src/llm/tokenizer/bpe.py#L210) |
