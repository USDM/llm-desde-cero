# Preparar los datos de entrenamiento

> Fuente: [preparar-datos.yaml](./preparar-datos.yaml). Si algo no cuadra, manda el YAML.

Antes de entrenar, los cuentos se convierten en números una sola vez y se guardan en disco.

## El viaje de una petición

1. El comando de preparar recibe el tokenizador, el fichero de cuentos y la carpeta de salida, y al terminar dice cuántos tokens hay en cada trozo. [[1]](#ref-1)
2. El texto se corta justo después de cada marca de fin de cuento, así que ningún cuento queda partido. [[2]](#ref-2)
3. Los últimos cuentos (un 5 %) se apartan para validación: el modelo nunca aprenderá de ellos y servirán para comprobar si aprende el lenguaje o solo memoriza. [[3]](#ref-3)
4. Cada trozo se convierte en números y se guarda con 2 bytes por número, que con 10.000 piezas sobra. [[4]](#ref-4)
5. Al entrenar, los ficheros se abren sin cargarlos enteros en memoria; solo se leen los trozos que se usan. [[5]](#ref-5)

Con TinyStories (22 MB) salen 5.189.519 tokens de entrenamiento y 272.228 de validación, en unos 5 segundos.

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | El comando prepare | `src/llm/data.py:14` | [abrir](../../../src/llm/data.py#L14) |
| <a id="ref-2"></a>2 | Cortar en cuentos | `src/llm/training/data.py:21` | [abrir](../../../src/llm/training/data.py#L21) |
| <a id="ref-3"></a>3 | Los últimos cuentos a validación | `src/llm/training/data.py:51` | [abrir](../../../src/llm/training/data.py#L51) |
| <a id="ref-4"></a>4 | Codificar y guardar en 2 bytes | `src/llm/training/data.py:57` | [abrir](../../../src/llm/training/data.py#L57) |
| <a id="ref-5"></a>5 | Abrir sin cargar entero | `src/llm/training/data.py:68` | [abrir](../../../src/llm/training/data.py#L68) |
