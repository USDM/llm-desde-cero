# Tokenizar texto (codificar y decodificar)

> Fuente: [tokenizar-texto.yaml](./tokenizar-texto.yaml). Si algo no cuadra, manda el YAML.

Con un tokenizador ya entrenado, cualquier frase se convierte en una lista de números y esa
lista vuelve a dar exactamente la misma frase, con tildes, emojis o saltos de línea. Cargando
el vocabulario oficial de GPT-2, nuestros números coinciden uno a uno con los de la
herramienta de OpenAI: prueba de que el algoritmo es el de verdad.

## El viaje de una frase

1. La frase se separa por las marcas de fin de cuento; cada marca va directa a su número. [[1]](#ref-1)
2. El resto se corta en palabras como en el entrenamiento, y cada palabra distinta se
   convierte una sola vez y se recuerda. [[2]](#ref-2)
3. Cada palabra empieza en bytes sueltos y se le aplican las abreviaturas aprendidas, siempre
   la que se aprendió antes de entre las que encajan, hasta que no queda ninguna. [[3]](#ref-3)
4. De vuelta, si llega un número que no existe, se avisa con ese número. [[4]](#ref-4)
5. Los números se cambian por sus bytes, se pegan y se leen como texto; si algo no forma
   un carácter válido aparece «�» en lugar de fallar. [[5]](#ref-5)
6. Desde la terminal, el comando de codificar enseña los números y debajo cada pieza, para
   ver dónde cortó. [[6]](#ref-6)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Marcas especiales | `src/llm/tokenizer/tokenizer.py:51` | [abrir](../../../src/llm/tokenizer/tokenizer.py#L51) |
| <a id="ref-2"></a>2 | Codificar una palabra con memoria | `src/llm/tokenizer/tokenizer.py:58` | [abrir](../../../src/llm/tokenizer/tokenizer.py#L58) |
| <a id="ref-3"></a>3 | Aplicar la fusión más antigua | `src/llm/tokenizer/tokenizer.py:74` | [abrir](../../../src/llm/tokenizer/tokenizer.py#L74) |
| <a id="ref-4"></a>4 | Número desconocido | `src/llm/tokenizer/tokenizer.py:85` | [abrir](../../../src/llm/tokenizer/tokenizer.py#L85) |
| <a id="ref-5"></a>5 | Bytes a texto | `src/llm/tokenizer/tokenizer.py:89` | [abrir](../../../src/llm/tokenizer/tokenizer.py#L89) |
| <a id="ref-6"></a>6 | Comando encode | `src/llm/tokenizer/__main__.py:35` | [abrir](../../../src/llm/tokenizer/__main__.py#L35) |
