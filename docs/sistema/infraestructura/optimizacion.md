# Optimización (medir el error y corregir los pesos)

> Fuente: [optimizacion.yaml](./optimizacion.yaml). Si algo no cuadra, manda el YAML.

El modelo aprende repitiendo un ciclo. Primero mide cuánto se equivoca: para cada posición
mira qué porcentaje dio a la palabra correcta, le aplica menos logaritmo y hace la media. Dar
el 100 % no cuesta nada; dar el 0,01 % cuesta 9,21, justo lo que vale adivinar al azar entre
10.000 palabras. [[1]](#ref-1) Esa cuenta se hace sin pasar por los porcentajes, restando antes
la puntuación mayor, para no desbordarse con números grandes. [[2]](#ref-2)

Después, cada peso se mueve con la receta AdamW: recuerda hacia dónde y cuánto se ha movido
antes, y además encoge un poco todos los pesos en cada paso para que no crezcan sin control.
[[3]](#ref-3) El tamaño del paso sube poco a poco al principio y baja en forma de coseno al
final. [[4]](#ref-4) Si los gradientes juntos son demasiado grandes, se encogen todos en la
misma proporción, para que un ejemplo raro no estropee lo aprendido. [[5]](#ref-5)

El historial de AdamW vive en memoria; a partir del entrenamiento real se guardará con el
resto del progreso. [[6]](#ref-6) De momento solo se ha probado memorizando una frase. [[7]](#ref-7)

Desde la fase 3, el recorte se calcula sin salir de la GPU y pide el número una sola vez; da exactamente lo mismo que antes. [[5]](#ref-5)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | La pérdida | `src/llm/training/loss.py:24` | [abrir](../../../src/llm/training/loss.py#L24) |
| <a id="ref-2"></a>2 | Sin desbordarse | `src/llm/training/loss.py:21` | [abrir](../../../src/llm/training/loss.py#L21) |
| <a id="ref-3"></a>3 | Encoger los pesos | `src/llm/training/optimizer.py:49` | [abrir](../../../src/llm/training/optimizer.py#L49) |
| <a id="ref-4"></a>4 | Bajada en coseno | `src/llm/training/optimizer.py:85` | [abrir](../../../src/llm/training/optimizer.py#L85) |
| <a id="ref-5"></a>5 | Recorte | `src/llm/training/optimizer.py:100` | [abrir](../../../src/llm/training/optimizer.py#L100) |
| <a id="ref-6"></a>6 | Historial de AdamW | `src/llm/training/optimizer.py:33` | [abrir](../../../src/llm/training/optimizer.py#L33) |
| <a id="ref-7"></a>7 | AdamW | `src/llm/training/optimizer.py:9` | [abrir](../../../src/llm/training/optimizer.py#L9) |
