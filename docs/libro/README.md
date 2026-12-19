# El libro del proyecto

**[llm-desde-cero.pdf](llm-desde-cero.pdf)**: el proyecto entero en un libro de 89 páginas, pensado para leerlo sin saber nada de IA y para poder escribir el modelo uno mismo.
- Sigue el orden de la web «La fábrica entera»: un capítulo por estación y, en cada bloque, la ficha (Problema, Qué, Entra → Sale, Para qué), el dibujo paso a paso, la capa «Con detalle» (formas, fórmula, ejemplo con números de juguete, números reales, símbolos) y «Escríbelo en código» (la función real con la explicación de cada línea).
- Los dibujos, las capas y las explicaciones de código salen de los mismos scripts que la web (`scripts/contenido_global.py`, `scripts/contenido_detalle.py`, `scripts/codigo_paso/`), así que libro y web dicen lo mismo con los mismos números.
- Recoge también «Cómo se conecta todo», el orden para construirlo («Constrúyelo tú»), la fase 3 para GPU, la metodología, el mapa del código y el glosario.

## Regenerarlo

```bash
uv run python scripts/libro/recoger_datos.py                               # los números reales (≈ 2,5 min, necesita runs/tiny y los datos)
uv run --with matplotlib --with pypdf python scripts/libro/construir.py    # carga el modelo, figuras, HTML y PDF (≈ 3 min)
```

Para imprimir el PDF hace falta Chromium a través de Playwright, y estas tres variables de entorno:
- `NODE_PATH`: la carpeta `node_modules` que contiene playwright.
- `CHROMIUM`: el ejecutable `chrome-headless-shell`.
- `LD_LIBRARY_PATH`: solo si el sistema no trae las librerías que Chromium necesita.
