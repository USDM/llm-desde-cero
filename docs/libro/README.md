# El libro del proyecto

**[llm-desde-cero.pdf](llm-desde-cero.pdf)**: el proyecto entero en un libro de 75 páginas, pensado para leerlo sin saber nada de IA.
- Explica cómo funciona un modelo de lenguaje y cómo se construye uno desde cero.
- Lleva el código, los dibujos, las cadenas «Cómo se conecta todo» y los números reales del modelo entrenado.
- Recoge también la metodología, la fase 3 preparada para GPU y lo que queda pendiente.

## Regenerarlo

```bash
uv run python scripts/libro/recoger_datos.py                               # los números reales (≈ 2,5 min, necesita runs/tiny y los datos)
uv run --with matplotlib --with pypdf python scripts/libro/construir.py    # figuras, HTML y PDF
```

Para imprimir el PDF hace falta Chromium a través de Playwright, y estas tres variables de entorno:
- `NODE_PATH`: la carpeta `node_modules` que contiene playwright.
- `CHROMIUM`: el ejecutable `chrome-headless-shell`.
- `LD_LIBRARY_PATH`: solo si el sistema no trae las librerías que Chromium necesita.
