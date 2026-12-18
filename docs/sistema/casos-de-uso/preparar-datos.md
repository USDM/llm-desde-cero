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

**Todos los cuentos (fase 3).** Con `--validation-from`, el fichero entero va a entrenamiento y la validación de siempre se copia tal cual. [[6]](#ref-6) El trabajo se reparte entre procesos en trozos que acaban justo después de un fin de cuento [[7]](#ref-7), y cada proceso lee su trozo del disco; `map` los devuelve en orden, así que el resultado es idéntico al de un solo proceso. [[8]](#ref-8) Los 2,2 GB de TinyStories se convierten en 541,6 M tokens en 141 s con 4 procesos.

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | El comando prepare | `src/llm/data.py:20` | [abrir](../../../src/llm/data.py#L20) |
| <a id="ref-2"></a>2 | Cortar en cuentos | `src/llm/training/data.py:23` | [abrir](../../../src/llm/training/data.py#L23) |
| <a id="ref-3"></a>3 | Los últimos cuentos a validación | `src/llm/training/data.py:70` | [abrir](../../../src/llm/training/data.py#L70) |
| <a id="ref-4"></a>4 | Codificar y guardar en 2 bytes | `src/llm/training/data.py:101` | [abrir](../../../src/llm/training/data.py#L101) |
| <a id="ref-5"></a>5 | Abrir sin cargar entero | `src/llm/training/data.py:171` | [abrir](../../../src/llm/training/data.py#L171) |
| <a id="ref-6"></a>6 | Copiar la validación de siempre | `src/llm/training/data.py:63` | [abrir](../../../src/llm/training/data.py#L63) |
| <a id="ref-7"></a>7 | Cortar después de un fin de cuento | `src/llm/training/data.py:121` | [abrir](../../../src/llm/training/data.py#L121) |
| <a id="ref-8"></a>8 | Procesos en paralelo, en orden | `src/llm/training/data.py:149` | [abrir](../../../src/llm/training/data.py#L149) |
