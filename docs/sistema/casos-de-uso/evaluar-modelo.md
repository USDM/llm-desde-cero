# Evaluar el modelo

> Fuente: [evaluar-modelo.yaml](./evaluar-modelo.yaml). Si algo no cuadra, manda el YAML.

Para saber cuánto mejoró el modelo sin leer cuentos «a ojo», el comando `python -m llm.evaluate --run DIR` pasa por cada checkpoint y lo mide con cuentos de validación, que el modelo nunca vio al entrenar. Si la carpeta no es de un entrenamiento, da un error con la ruta. [[1]](#ref-1)

**Perplejidad.** Se cortan las primeras 512 ventanas de 128 tokens, sin solaparse, siempre las mismas. [[2]](#ref-2) La pérdida media de todas sus predicciones, elevada a e, es la perplejidad: «entre cuántas palabras duda el modelo, de media». [[3]](#ref-3)

**Examen.** Se tapan 100 palabras enteras de 3 letras o más [[4]](#ref-4), cada una con los 32 tokens anteriores del mismo cuento como pregunta [[5]](#ref-5), elegidas con una semilla fija para que sea siempre el mismo examen [[6]](#ref-6) y se construye una vez para todos los checkpoints. [[7]](#ref-7) Acierto top-1: la palabra es la favorita del modelo; top-5: está entre sus 5 favoritas. [[8]](#ref-8) La tabla se guarda en `evaluation.json`. [[9]](#ref-9)

**Medido (runs/tiny).** Paso 0: perplejidad 10.100,8 (≈ el vocabulario: no sabe nada), top-1 0 %, top-5 0 %. Paso 702: perplejidad 23,6, top-1 28 %, top-5 45 %. Menos de 12 s por checkpoint en CPU. Con 100 preguntas, diferencias de 1–3 puntos son ruido.

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Error si no hay run.json | `src/llm/evaluate.py:30` | [abrir](../../../src/llm/evaluate.py#L30) |
| <a id="ref-2"></a>2 | Cuántas ventanas | `src/llm/evaluation.py:32` | [abrir](../../../src/llm/evaluation.py#L32) |
| <a id="ref-3"></a>3 | e^(pérdida media) | `src/llm/evaluation.py:42` | [abrir](../../../src/llm/evaluation.py#L42) |
| <a id="ref-4"></a>4 | Palabras enteras | `src/llm/evaluation.py:50` | [abrir](../../../src/llm/evaluation.py#L50) |
| <a id="ref-5"></a>5 | Contexto del mismo cuento | `src/llm/evaluation.py:67` | [abrir](../../../src/llm/evaluation.py#L67) |
| <a id="ref-6"></a>6 | Semilla fija | `src/llm/evaluation.py:71` | [abrir](../../../src/llm/evaluation.py#L71) |
| <a id="ref-7"></a>7 | Un examen para todos | `src/llm/evaluate.py:41` | [abrir](../../../src/llm/evaluate.py#L41) |
| <a id="ref-8"></a>8 | Las 5 favoritas | `src/llm/evaluation.py:81` | [abrir](../../../src/llm/evaluation.py#L81) |
| <a id="ref-9"></a>9 | Guardar la tabla | `src/llm/evaluate.py:49` | [abrir](../../../src/llm/evaluate.py#L49) |
