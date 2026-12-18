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
- Cada PR incluye un **recorrido** en `docs/recorridos/<ticket>.md` (y su fila en
  `docs/recorridos/README.md`) con dos partes: (1) **la fábrica**: un ejemplo de entrada
  pequeño que pasa por **todas** las funciones que crea o cambia el PR (empieza con un
  mapa función → estación; si una no aparece, la fábrica está incompleta), mostrando qué entra, qué función lo transforma y qué
  sale en cada estación, hasta el producto final. Antes de las estaciones: **qué queremos lograr al final** y un
  **glosario** de los términos que aparecen. Cada estación lleva su trozo de salida y, debajo,
  en llano: **qué entra · el problema que resuelve · qué hace · qué queremos lograr · qué
  sale**, citando los números de la salida. Si los tensores son grandes, una versión
  **en miniatura** (`--mini`) donde se vean todos los números. La salida se genera **ejecutando** un
  script `scripts/fabrica_<pieza>.py` (nunca inventada) que Uriel puede correr con su propio
  texto; (2) **el código** función por función, con el fragmento y la explicación en llano
  debajo, y enlace a la línea.
- **Página visual por PR, también en los PRs de suite de pruebas** (ahí explica cada promesa
  con un dibujo y cómo se comprobará; Uriel la pidió en el PR #31). Formato validado por Uriel en el PR #20, `docs/visual/atencion.html`):
  una sola página con scroll, que **empieza con un recuadro «En una frase»** (todo el proceso
  en un solo párrafo, como Uriel lo diría bien dicho), generada por `scripts/visual_<pieza>.py` con los números reales
  (plantilla en `scripts/plantillas/`). Estructura fija: (0) qué queremos conseguir;
  (1) **diccionario**: cada idea nueva definida con un dibujo antes de usarla; (2) un **bloque
  por paso** con *qué es · por qué (el problema) · para qué · palabras nuevas · entrada → salida
  (con la forma dicha en palabras) · cómo (animación que arranca al llegar, con «repetir»)*;
  (3) **cómo se conecta todo**: seguir **un mismo número** por toda la cadena de cálculos (de
  dónde sale cada valor y adónde va, con los números reales y flechas hacia delante / hacia
  atrás); **cada eslabón** con su *fórmula · la fórmula con los números reales sustituidos ·
  qué significa*, y las fórmulas comprobadas contra el código (p. ej. gradiente a mano = PyTorch)
  + una tabla «cálculo · usa · produce · lo usa después» (pedido por Uriel en el PR #22:
  «no fui capaz de conectar todo»); (4) todo junto. Mapa lateral fijo. Nunca suponer que Uriel conoce un término.
  Con página visual, **ella es la explicación principal** y el recorrido queda como referencia
  (salida de la fábrica + «qué mirar» + código explicado), sin repetir las seis preguntas por
  estación (Uriel, 2026-12-18, opción A).
- El código se comenta para quien aprende: qué hace cada bloque y por qué, con
  las formas de los tensores (`# (batch, seq, d_model)`).
- Sin GPU local: tests y entrenamientos diminutos en CPU; entrenamientos reales
  en GPU alquilada a partir de la fase 3.
- Comandos: `uv sync`, `uv run pytest`.
