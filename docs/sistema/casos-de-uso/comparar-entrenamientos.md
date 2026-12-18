# Comparar entrenamientos

> Fuente: [comparar-entrenamientos.yaml](./comparar-entrenamientos.yaml). Si algo no cuadra, manda el YAML.

`python -m llm.compare --runs …` pone varios entrenamientos en una tabla, leyendo solo su `run.json` y su `metrics.jsonl`. De cada uno toma la medida final de validación [[1]](#ref-1) y los tokens que de verdad leyó, que son pasos × lote × contexto, aunque se parara antes por el tope de minutos. [[2]](#ref-2) Con `--best` dice cuál tuvo menor pérdida de validación; el script del barrido lo usa para entrenar la ley de escala con lo mejor. [[3]](#ref-3)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | La medida final | `src/llm/compare.py:30` | [abrir](../../../src/llm/compare.py#L30) |
| <a id="ref-2"></a>2 | Tokens vistos | `src/llm/compare.py:40` | [abrir](../../../src/llm/compare.py#L40) |
| <a id="ref-3"></a>3 | El mejor | `src/llm/compare.py:60` | [abrir](../../../src/llm/compare.py#L60) |
