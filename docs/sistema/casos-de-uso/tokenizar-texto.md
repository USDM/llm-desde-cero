# Tokenizar texto (codificar y decodificar)

> Fuente: [tokenizar-texto.yaml](./tokenizar-texto.yaml). Si algo no cuadra, manda el YAML.

_Promesa escrita antes del código (TK-tokenizador-bpe-3)._

Con un tokenizador ya entrenado, cualquier frase se convierte en números y vuelve idéntica.
Las abreviaturas se aplican en el mismo orden en que se aprendieron, la marca de fin de
cuento siempre es un único número, y un número que no existe da un error claro.
