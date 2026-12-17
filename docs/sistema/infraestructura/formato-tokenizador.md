# Formato del tokenizador en disco

> Fuente: [formato-tokenizador.yaml](./formato-tokenizador.yaml). Si algo no cuadra, manda el YAML.

Un tokenizador entrenado se guarda como una carpeta con dos ficheros de texto que se pueden
abrir y leer: el vocabulario (cada pieza con su número) y la lista de fusiones en el orden en
que se aprendieron, una por línea. [[1]](#ref-1)

Las piezas son bytes, y muchos bytes no se pueden escribir tal cual en un texto. Por eso se usa
la misma traducción que GPT-2: cada byte tiene un carácter visible, y el espacio se escribe
«Ġ». Así una pieza como « the» aparece como `Ġthe`. [[2]](#ref-2) Como ninguna pieza tiene un
espacio de verdad, en la lista de fusiones el único espacio de cada línea separa las dos
mitades. [[3]](#ref-3)

Cargar un tokenizador solo lee texto: nunca ejecuta código. [[4]](#ref-4) Las marcas
especiales no se guardan aparte; al cargar se indica cuáles son, y por defecto es la de fin
de cuento. [[5]](#ref-5)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Guardar | `src/llm/tokenizer/gpt2_format.py:56` | [abrir](../../../src/llm/tokenizer/gpt2_format.py#L56) |
| <a id="ref-2"></a>2 | Tabla byte → carácter visible | `src/llm/tokenizer/gpt2_format.py:26` | [abrir](../../../src/llm/tokenizer/gpt2_format.py#L26) |
| <a id="ref-3"></a>3 | Separar las dos mitades | `src/llm/tokenizer/gpt2_format.py:86` | [abrir](../../../src/llm/tokenizer/gpt2_format.py#L86) |
| <a id="ref-4"></a>4 | Cargar | `src/llm/tokenizer/gpt2_format.py:73` | [abrir](../../../src/llm/tokenizer/gpt2_format.py#L73) |
| <a id="ref-5"></a>5 | Marcas al cargar | `src/llm/tokenizer/tokenizer.py:100` | [abrir](../../../src/llm/tokenizer/tokenizer.py#L100) |
