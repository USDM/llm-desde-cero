# Animaciones

Páginas animadas, paso a paso, con los **números reales** del código (las genera un script que
ejecuta el modelo; no hay números escritos a mano).

| Pieza | Página | Cómo regenerarla |
|---|---|---|
| Atención y RoPE (PR #20) | [atencion.html](atencion.html) | `uv run python scripts/visual_atencion.py ["tu frase"]` |

Para verla: abre el `.html` en el navegador (doble clic), o sírvela con
`python3 -m http.server 8765` desde esta carpeta y entra en `http://localhost:8765/atencion.html`.
