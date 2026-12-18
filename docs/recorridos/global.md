# Recorrido global — la fábrica entera con un mismo texto

> 🎬 **Explicación visual principal**: [`docs/visual/global.html`](../visual/global.html) (se regenera con `uv run python scripts/visual_global.py`).
>
> Fábrica: [`scripts/fabrica_global.py`](../../scripts/fabrica_global.py). Usa el código real del repositorio y el modelo entrenado de `runs/tiny`, y comprueba con `assert` cada cuenta que rehace a mano: atención, bloques, porcentaje final y un paso de AdamW.

**En una frase.** El tokenizador parte el texto en piezas con número. El modelo convierte cada número en un vector, lo pasa por 4 bloques (atención + SwiGLU, sumando correcciones) y da un porcentaje a cada palabra posible como siguiente. La pérdida (−ln del porcentaje de la correcta) dice cuánto falló, y AdamW mueve los 3,4 M de pesos para fallar menos. Al generar se elige palabra a palabra, con caché y filtros, y al evaluar se mide con cuentos que el modelo nunca usó para aprender.

## La salida real

```bash
uv run python scripts/fabrica_global.py
```

```text
TEXTO: Once upon a time, a girl named Zuzanna found a shiny key under the old oak tree. She ran home to show her mom, but the key was gone. Zuzanna was very sad.

━━ 1. Tokenizador · corpus 22,502,601 bytes, 27,631 cuentos → 9,743 fusiones, vocabulario 10,000
   primeras fusiones aprendidas: ␣+t→␣t · h+e→he · ␣+a→␣a · ␣+s→␣s · ␣+w→␣w · ␣t+he→␣the · n+d→nd · e+d→ed · ␣+b→␣b · ␣t+o→␣to · ␣a+nd→␣and · ␣+h→␣h
   pretokens (38): ['Once', ' upon', ' a', ' time', ',', ' a', ' girl', ' named', ' Zuzanna', ' found', ' a', ' shiny', ' key', ' under', ' the', ' old', ' oak', ' tree', '.', ' She', ' ran', ' home', ' to', ' show', ' her', ' mom', ',', ' but', ' the', ' key', ' was', ' gone', '.', ' Zuzanna', ' was', ' very', ' sad', '.']
   ' Zuzanna': [␣][Z][u][z][a][n][n][a] → [␣][Z][u][z][an][n][a] (rango 45) → [␣Z][u][z][an][n][a] (rango 1539) → [␣Z][u][z][an][na] (rango 4379) → [␣Z][u][z][anna] (rango 5995)
   ' shiny': [␣][s][h][i][n][y] → [␣s][h][i][n][y] (rango 3) → [␣s][h][in][y] (rango 14) → [␣sh][in][y] (rango 134) → [␣sh][iny] (rango 495) → [␣shiny] (rango 642)
   ' girl': [␣][g][i][r][l] → [␣g][i][r][l] (rango 39) → [␣g][ir][l] (rango 48) → [␣gir][l] (rango 213) → [␣girl] (rango 216)
   154 bytes → 44 tokens: [427, 437, 259, 396, 44, 259, 473, 402, 1796, 117, 122, 6252, 504, 259, 899, 1615, 777, 262, 766, 3817, 497, 46, 342, 596, 578, 266, 708, 336, 388, 44, 411, 262, 1615, 283, 1352, 46, 1796, 117, 122, 6252, 283, 378, 494, 46]

━━ 2. Datos · train 5,189,519 tokens · val 272,228 · 4.12 bytes por token
   entrada  ' that he did not notice the judge walking towards him. The judge said, "'
   objetivo ' he did not notice the judge walking towards him. The judge said, "Hi'
   entrada  '.\nHer mommy hugged her and gave her something special - a small red scale'
   objetivo '\nHer mommy hugged her and gave her something special - a small red scale.'

━━ 3. Modelo del paso 702 · 3,413,120 parámetros: Embedding 1,280,000 · Atención (W_Q, W_K, W_V, W_O) 262,144 · SwiGLU (W₁, W₂, W₃) 589,824 · RMSNorm 1,152 · Capa de salida 1,280,000
   tamaño del vector de cada palabra tras Embedding y cada bloque (primeras 6): [[9.26, 10.46, 9.82, 10.93, 10.36, 9.82], [21.93, 17.29, 15.93, 13.94, 13.77, 19.24], [27.0, 22.88, 18.71, 16.78, 16.04, 22.32], [32.5, 27.14, 20.89, 20.93, 19.73, 23.77], [38.44, 37.23, 26.91, 29.99, 26.02, 28.68]]
   bloque 1, «She» mira sobre todo a: cabeza 0: ' Z' 15% · cabeza 1: '.' 13% · cabeza 2: ' upon' 18% · cabeza 3: ' a' 22%
   bloque 2, «She» mira sobre todo a: cabeza 0: ' found' 19% · cabeza 1: ' a' 26% · cabeza 2: ' under' 28% · cabeza 3: ' under' 26%
   bloque 3, «She» mira sobre todo a: cabeza 0: '.' 84% · cabeza 1: ' under' 67% · cabeza 2: ' a' 27% · cabeza 3: '.' 95%
   bloque 4, «She» mira sobre todo a: cabeza 0: '.' 72% · cabeza 1: ' She' 86% · cabeza 2: ' She' 20% · cabeza 3: '.' 74%
   lente tras « named»: Embedding: ' said' 1% | bloque 1: ' Tim' 4% | bloque 2: ' Tim' 19% | bloque 3: ' Tim' 26% | bloque 4: ' Lily' 19%
   lente tras el 2.º « Z»: Embedding: ' at' 1% | bloque 1: '!' 1% | bloque 2: ',' 18% | bloque 3: ',' 30% | bloque 4: ' was' 26%
   tras     'Once' → real    ' upon' p=0.8593 pérdida=0.152 puesto     1 · favoritas: ' upon' 86%, ' there' 6%, ' in' 2%
   tras    ' upon' → real       ' a' p=0.9788 pérdida=0.021 puesto     1 · favoritas: ' a' 98%, ' many' 0%, ' an' 0%
   tras       ' a' → real    ' time' p=0.9903 pérdida=0.010 puesto     1 · favoritas: ' time' 99%, ' little' 0%, ' while' 0%
   tras    ' time' → real        ',' p=0.9469 pérdida=0.055 puesto     1 · favoritas: ',' 95%, '.' 1%, ' there' 0%
   tras        ',' → real       ' a' p=0.0063 pérdida=5.061 puesto     3 · favoritas: ' there' 90%, ' in' 6%, ' a' 1%
   tras       ' a' → real    ' girl' p=0.0055 pérdida=5.211 puesto     9 · favoritas: ' little' 33%, ' small' 17%, ' big' 15%
   tras    ' girl' → real   ' named' p=0.8703 pérdida=0.139 puesto     1 · favoritas: ' named' 87%, ' called' 3%, ' came' 2%
   tras   ' named' → real       ' Z' p=0.0000 pérdida=14.305 puesto  9520 · favoritas: ' Lily' 19%, ' Tom' 10%, ' Tim' 9%
   tras       ' Z' → real        'u' p=0.0000 pérdida=12.189 puesto  2793 · favoritas: '.' 23%, ',' 21%, ' came' 6%
   tras        'u' → real        'z' p=0.0000 pérdida=13.327 puesto  5071 · favoritas: '.' 24%, ' was' 13%, ',' 3%
   tras        'z' → real     'anna' p=0.0000 pérdida=13.526 puesto  7834 · favoritas: '.' 51%, ' with' 3%, ',' 2%
   tras     'anna' → real   ' found' p=0.0002 pérdida=8.641 puesto   180 · favoritas: ' in' 26%, '.' 11%, ' on' 9%
   tras   ' found' → real       ' a' p=0.5554 pérdida=0.588 puesto     1 · favoritas: ' a' 56%, '.' 8%, ' the' 6%
   tras       ' a' → real   ' shiny' p=0.0105 pérdida=4.553 puesto     7 · favoritas: ' big' 30%, ' little' 7%, ' small' 7%
   tras   ' shiny' → real     ' key' p=0.0026 pérdida=5.954 puesto    47 · favoritas: ' thing' 4%, ' toy' 3%, ' ball' 3%
   tras     ' key' → real   ' under' p=0.0035 pérdida=5.652 puesto    15 · favoritas: '.' 60%, ' in' 13%, ' on' 6%
   tras   ' under' → real     ' the' p=0.3907 pérdida=0.940 puesto     1 · favoritas: ' the' 39%, ' a' 39%, ' her' 5%
   tras     ' the' → real     ' old' p=0.0011 pérdida=6.784 puesto   101 · favoritas: ' park' 9%, ' sky' 3%, ' water' 3%
   tras     ' old' → real     ' oak' p=0.0006 pérdida=7.488 puesto   205 · favoritas: ' tree' 8%, ' man' 7%, ' house' 4%
   tras     ' oak' → real    ' tree' p=0.1514 pérdida=1.888 puesto     1 · favoritas: ' tree' 15%, ' box' 4%, ' house' 4%
   tras    ' tree' → real        '.' p=0.8438 pérdida=0.170 puesto     1 · favoritas: '.' 84%, ' with' 5%, ' and' 2%
   tras        '.' → real     ' She' p=0.1708 pérdida=1.767 puesto     1 · favoritas: ' She' 17%, ' One' 13%, '\n' 9%
   tras     ' She' → real     ' ran' p=0.0043 pérdida=5.457 puesto    24 · favoritas: ' was' 30%, ' loved' 11%, ' had' 9%
   tras     ' ran' → real    ' home' p=0.0026 pérdida=5.967 puesto    30 · favoritas: ' to' 49%, ' and' 8%, ' away' 6%
   tras    ' home' → real      ' to' p=0.0240 pérdida=3.729 puesto     4 · favoritas: ',' 47%, ' and' 18%, ' with' 17%
   tras      ' to' → real    ' show' p=0.0110 pérdida=4.513 puesto    17 · favoritas: ' play' 11%, ' see' 8%, ' make' 4%
   tras    ' show' → real     ' her' p=0.2847 pérdida=1.256 puesto     1 · favoritas: ' her' 28%, ' it' 10%, ' his' 6%
   tras     ' her' → real     ' mom' p=0.1963 pérdida=1.628 puesto     1 · favoritas: ' mom' 20%, ' friends' 9%, ' to' 5%
   tras     ' mom' → real        ',' p=0.1977 pérdida=1.621 puesto     1 · favoritas: ',' 20%, ' the' 11%, ' and' 10%
   tras        ',' → real     ' but' p=0.1855 pérdida=1.685 puesto     2 · favoritas: ' and' 24%, ' but' 19%, ' "' 6%
   tras     ' but' → real     ' the' p=0.0373 pérdida=3.288 puesto     6 · favoritas: ' she' 34%, ' he' 18%, ' it' 12%
   tras     ' the' → real     ' key' p=0.0008 pérdida=7.103 puesto   147 · favoritas: ' bird' 7%, ' little' 7%, ' sun' 3%
   tras     ' key' → real     ' was' p=0.6129 pérdida=0.490 puesto     1 · favoritas: ' was' 61%, ' could' 6%, ' had' 4%
   tras     ' was' → real    ' gone' p=0.0148 pérdida=4.211 puesto    11 · favoritas: ' too' 13%, ' not' 8%, ' very' 6%
   tras    ' gone' → real        '.' p=0.5824 pérdida=0.541 puesto     1 · favoritas: '.' 58%, '!' 8%, ',' 8%
   tras        '.' → real       ' Z' p=0.0000 pérdida=15.383 puesto  8909 · favoritas: '\n' 26%, ' She' 22%, ' The' 5%
   tras       ' Z' → real        'u' p=0.0000 pérdida=11.379 puesto  2106 · favoritas: ' was' 26%, ',' 20%, ' had' 2%
   tras        'u' → real        'z' p=0.0000 pérdida=10.867 puesto  3741 · favoritas: ' was' 14%, ' said' 3%, "'s" 3%
   tras        'z' → real     'anna' p=0.0000 pérdida=11.492 puesto  7667 · favoritas: ',' 12%, ' and' 7%, '!' 6%
   tras     'anna' → real     ' was' p=0.0037 pérdida=5.592 puesto    40 · favoritas: ' and' 16%, ' on' 7%, ',' 7%
   tras     ' was' → real    ' very' p=0.0576 pérdida=2.854 puesto     2 · favoritas: ' so' 16%, ' very' 6%, ' too' 5%
   tras    ' very' → real     ' sad' p=0.0323 pérdida=3.432 puesto     3 · favoritas: ' happy' 18%, ' excited' 4%, ' sad' 3%
   tras     ' sad' → real        '.' p=0.4817 pérdida=0.730 puesto     1 · favoritas: '.' 48%, ' and' 22%, ',' 12%
   pérdida media 4.9218 → perplejidad del texto 137.25

━━ 4. Un paso de AdamW con este texto · lr 0.000143 · pérdida 4.9218 → 4.7804 · norma 7.5172 (escala 0.133)
   peso Embedding[' girl'][0]: w -0.311748 · g 0.000404 · m -4.618e-05→-1.127e-06 · v 1.064e-08→1.828e-08 · w nuevo -0.311742

━━ 5. Generar (T 0.8, top-k 40, top-p 0.9, semilla 7): '\nOne day, the bird was scared. She thought it was a good time to play with. It was a good friend. It was a big'
   caché  44 · quedan   9 · elige       '\n' · '\n' 56%, ' She' 24%, ' Lily' 5%
   caché  45 · quedan  18 · elige      'One' · 'One' 30%, 'The' 27%, '"' 6%
   caché  46 · quedan   1 · elige     ' day' · ' day' 100%
   caché  47 · quedan   1 · elige        ',' · ',' 100%
   caché  48 · quedan  17 · elige     ' the' · ' Lily' 20%, ' the' 20%, ' a' 8%
   caché  49 · quedan  17 · elige    ' bird' · ' little' 31%, ' bird' 23%, ' boy' 8%
   caché  50 · quedan  12 · elige     ' was' · ' saw' 24%, ' was' 23%, ' went' 11%
   caché  51 · quedan  26 · elige  ' scared' · ' playing' 24%, ' walking' 13%, ' very' 10%
   con caché 0.542 s · sin caché 0.526 s · ¿idéntico? True

━━ 6. Evaluar: paso 0: ppl 10100.8, top-1 0% · paso 200: ppl 49.95, top-1 16% · paso 400: ppl 29.32, top-1 22% · paso 600: ppl 24.59, top-1 26% · paso 702: ppl 23.55, top-1 28%
```

## Qué mirar

- **Tokenizador.**
  - «␣girl» y «␣shiny» quedan en una pieza cada una.
  - «␣Zuzanna» queda en 4 (␣Z · u · z · anna): el tokenizador nunca la vio entera.
- **Atención.**
  - En los bloques 3 y 4 muchas cabezas dejan la atención en un «.»: es su sitio de descanso cuando no hay nada mejor que mirar.
  - «She» casi no mira a «Zuzanna».
- **Lente tras « named».** El Embedding solo no sabe qué viene («said» 1 %). En los bloques 2–3 ya sabe que viene un nombre («Tim»), y el bloque 4 lo cambia a «Lily».
- **Copiar.** El segundo «Zuzanna» falla igual que el primero: el modelo aún no sabe copiar un nombre que ya apareció (le falta una cabeza de inducción).
- **Perplejidad.** La de este texto es 137,3 y la de los cuentos normales 23,6. Si se quitan las 8 piezas de «Zuzanna», la del texto sería parecida a la de un cuento normal.
- **Un paso de AdamW con este texto.**
  - La norma de los gradientes es 7,52, así que todos se recortan × 0,133.
  - La pérdida del texto baja de 4,9218 a 4,7804.
- **Generar.** Con caché y sin caché sale el mismo texto, y con caché es más rápido.

---

# Parte 2 — Dónde está el código

La tabla «Dónde vive cada paso en el código» de la página (sección 11) dice el archivo, las funciones y el PR de cada estación. El código de cada pieza está explicado en el recorrido de su PR (ver [README](README.md)).
