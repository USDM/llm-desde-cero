# Formato del tokenizador en disco

> Fuente: [formato-tokenizador.yaml](./formato-tokenizador.yaml). Si algo no cuadra, manda el YAML.

_Promesa escrita antes del código (TK-tokenizador-bpe-3)._

Un tokenizador entrenado se guarda como una carpeta con dos ficheros de texto: el
vocabulario y la lista de fusiones en orden, igual que los publica GPT-2. Se pueden abrir y
leer; el espacio aparece como «Ġ». Cargar uno nunca ejecuta código.
