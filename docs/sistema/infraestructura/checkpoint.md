# Checkpoints (el progreso guardado)

> Fuente: [checkpoint.yaml](./checkpoint.yaml). Si algo no cuadra, manda el YAML.

Un checkpoint es un fichero con todo lo necesario para seguir un entrenamiento exactamente donde se quedó: los pesos, la memoria del optimizador, el número de paso, la configuración y el estado del azar que elige los lotes. Sin la memoria del optimizador o el estado del azar, retomar daría otro resultado. [[1]](#ref-1)

Se guarda como un fichero en la carpeta del entrenamiento, uno por cada momento guardado. [[2]](#ref-2) Cargarlo solo lee números: nunca ejecuta código, y los pone en la CPU, así que uno hecho en la GPU se usa en casa. [[3]](#ref-3)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Qué se guarda | `src/llm/training/checkpoint.py:21` | [abrir](../../../src/llm/training/checkpoint.py#L21) |
| <a id="ref-2"></a>2 | Escribir el fichero | `src/llm/training/checkpoint.py:25` | [abrir](../../../src/llm/training/checkpoint.py#L25) |
| <a id="ref-3"></a>3 | Cargar sin ejecutar código | `src/llm/training/checkpoint.py:34` | [abrir](../../../src/llm/training/checkpoint.py#L34) |
