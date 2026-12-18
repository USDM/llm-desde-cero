# Dispositivo y precisión

> Fuente: [dispositivo.yaml](./dispositivo.yaml). Si algo no cuadra, manda el YAML.

Un solo sitio decide dónde se calcula y con qué precisión. Con «auto» se usa la GPU si hay, y si no la CPU; pedir la GPU sin tenerla da un error claro. [[1]](#ref-1) En la GPU, las multiplicaciones van en bfloat16, que tiene 16 bits y el mismo rango que float32; en la CPU, float32 de siempre. [[2]](#ref-2)

Solo lo que pasa dentro de autocast, que son las multiplicaciones del modelo, va en 16 bits. Los pesos, AdamW, RMSNorm y la pérdida siguen en 32. [[3]](#ref-3) Los datos se mandan donde estén los pesos del modelo. [[4]](#ref-4)

**Límite.** Aquí no hay GPU: el camino de la GPU solo se ha probado con bf16 en la CPU. La prueba de verdad es la prueba de humo, al alquilar. [[5]](#ref-5)

## Referencias al código

| # | Qué es | Ruta | Enlace |
|---|---|---|---|
| <a id="ref-1"></a>1 | Error sin GPU | `src/llm/device.py:22` | [abrir](../../../src/llm/device.py#L22) |
| <a id="ref-2"></a>2 | bf16 en GPU, fp32 en CPU | `src/llm/device.py:29` | [abrir](../../../src/llm/device.py#L29) |
| <a id="ref-3"></a>3 | autocast | `src/llm/device.py:47` | [abrir](../../../src/llm/device.py#L47) |
| <a id="ref-4"></a>4 | Dónde están los pesos | `src/llm/device.py:39` | [abrir](../../../src/llm/device.py#L39) |
| <a id="ref-5"></a>5 | Elegir dispositivo | `src/llm/device.py:15` | [abrir](../../../src/llm/device.py#L15) |
