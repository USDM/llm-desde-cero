# Entrenar el modelo

> Fuente: [entrenar-modelo.yaml](./entrenar-modelo.yaml). Si algo no cuadra, manda el YAML.

El entrenamiento repite el ciclo de aprendizaje con trozos al azar de los cuentos y deja en una carpeta la configuración, las medidas y el progreso guardado.

## El viaje de una petición

1. Antes de aprender nada guarda el modelo tal cual, al azar, para poder comparar el antes y el después. [[1]](#ref-1)
2. En cada paso: fija el tamaño del paso, saca un lote al azar, mide el error, calcula hacia dónde mover cada número, recorta y mueve. [[2]](#ref-2)
3. Si el error se rompe (no es un número), para con un mensaje; lo guardado antes sigue intacto. [[3]](#ref-3)
4. Cada 100 pasos mide el error con cuentos que nunca usa para aprender. [[4]](#ref-4)
5. Cada 200 pasos guarda el progreso, y también al terminar. [[5]](#ref-5)
6. Si se le pide retomar, sigue desde el último progreso guardado y el resultado es exactamente el mismo que si no hubiera parado. [[6]](#ref-6)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Guardar el paso 0 | `src/llm/train.py:86` | [abrir](../../../src/llm/train.py#L86) |
| <a id="ref-2"></a>2 | Un paso de entrenamiento | `src/llm/training/loop.py:28` | [abrir](../../../src/llm/training/loop.py#L28) |
| <a id="ref-3"></a>3 | Parar si el error se rompe | `src/llm/train.py:102` | [abrir](../../../src/llm/train.py#L102) |
| <a id="ref-4"></a>4 | Medir con cuentos no vistos | `src/llm/train.py:108` | [abrir](../../../src/llm/train.py#L108) |
| <a id="ref-5"></a>5 | Guardar cada 200 pasos | `src/llm/train.py:113` | [abrir](../../../src/llm/train.py#L113) |
| <a id="ref-6"></a>6 | Retomar | `src/llm/train.py:82` | [abrir](../../../src/llm/train.py#L82) |
