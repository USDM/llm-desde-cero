# llm-desde-cero — cómo trabajamos

- Proyecto de **aprendizaje**: Uriel quiere entender cada pieza del LLM.
- Se trabaja con la **metodología** (MCP `metodologia`): cada pieza es una FEAT
  con su Need → especificar → planear → construir → validar → entregar.
- **Claude escribe el código; Uriel revisa y pregunta.** Todo cambio entra por
  **PR** en GitHub (nunca commit directo a `main`), una pieza por PR, pequeña.
- Cada PR lleva en la descripción una sección **«Cómo funciona»**: la idea en
  llano, el porqué de cada decisión y a qué clase del temario corresponde, con
  enlaces a las líneas clave. Las dudas de Uriel van como comentarios en línea
  del PR y se contestan ahí mismo.
- El código se comenta para quien aprende: qué hace cada bloque y por qué, con
  las formas de los tensores (`# (batch, seq, d_model)`).
- Sin GPU local: tests y entrenamientos diminutos en CPU; entrenamientos reales
  en GPU alquilada a partir de la fase 3.
- Comandos: `uv sync`, `uv run pytest`.
