# Entrenar el tokenizador

> Fuente: [entrenar-tokenizador.yaml](./entrenar-tokenizador.yaml). Si algo no cuadra, manda el YAML.

_Promesa escrita antes del código (TK-tokenizador-bpe-2). El recorrido por el código se
completa al cerrar el ticket._

Le das un texto y un tamaño de vocabulario. El entrenamiento empieza con los 256 bytes,
corta el texto en palabras como GPT-2, cuenta qué par de piezas aparece más veces pegado y
lo fusiona en una pieza nueva; repite hasta llegar al tamaño pedido. `<|endoftext|>` separa
documentos y nunca se fusiona. Si dos pares empatan, gana siempre el mismo, así que el
resultado es reproducible.
