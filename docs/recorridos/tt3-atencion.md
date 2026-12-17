# Recorrido — TK-transformer-3: RoPE y la atención

> Código: [`src/llm/model/attention.py`](../../src/llm/model/attention.py) · Issue #13 · Ficha: [Modelo Transformer](../sistema/infraestructura/modelo-transformer.md)

> 🎬 **Animación paso a paso** con los mismos números: [`docs/visual/atencion.html`](../visual/atencion.html) (ábrela en el navegador; se regenera con `uv run python scripts/visual_atencion.py`).

---

# Parte 1 — La fábrica

## Antes de empezar: ¿qué queremos lograr?

En el PR #19 cada palabra viajaba **sola**: la predicción tras «time» no sabía que antes iba «Once
upon a». Sin eso es imposible predecir bien. Tras «Once upon a time» suele venir «,», pero tras
«What a time» no.

La **atención** resuelve eso: deja que cada palabra **mire a las anteriores y tome información de
ellas**. Y **RoPE** le dice a qué distancia está cada una.

| Palabra | Puede mirar a | No puede mirar a |
|---|---|---|
| «Once» | Once | upon, a, time |
| «upon» | Once, upon | a, time |
| «a» | Once, upon, a | time |
| «time» | Once, upon, a, time | — |

Nunca se mira **el futuro**: al predecir la palabra siguiente, el modelo no puede haberla visto.

## Las palabras que vas a ver

| Término | Qué es | Ejemplo |
|---|---|---|
| **Consulta (Q)** | Vector de «qué busco» de cada palabra | lo que «time» necesita saber |
| **Clave (K)** | Vector de «qué ofrezco»: la etiqueta con la que una palabra se anuncia | la de «Once» |
| **Valor (V)** | Vector de «qué entrego si me eligen» | la información de «Once» |
| **Puntuación de atención** | Cuánto encaja la consulta de una palabra con la clave de otra | Q(time)·K(Once) |
| **Peso de atención** | La puntuación convertida en probabilidad: qué fracción mira cada palabra a cada otra | 26 % |
| **Cabeza** | Una búsqueda independiente. Con varias cabezas, cada palabra busca varias cosas a la vez | 2 en la miniatura, 4 en el modelo real |
| **Máscara causal** | Lo que tapa el futuro | −∞ encima de la diagonal |
| **Ángulo / giro (RoPE)** | Cómo se marca la posición: cada pareja de números se gira según dónde está la palabra | 57,3° por posición |
| **−∞** | «Menos infinito»: tras softmax da exactamente 0 | |

## La fábrica en miniatura

La miniatura usa vectores de **4** números repartidos en **2 cabezas de 2**. Con 2 números, cada
vector de una cabeza es un **punto en un plano**, así que los giros de RoPE se ven como ángulos.
El modelo real usa 128 números en 4 cabezas de 32. Las operaciones son las mismas.

```bash
uv run python scripts/fabrica_atencion.py --mini
uv run python scripts/fabrica_atencion.py --mini "tu frase"
```

### La entrada

```text
ENTRADA: 'Once upon a time' → [427, 437, 259, 396] ['Once', 'Ġupon', 'Ġa', 'Ġtime']
   Embedding + RMSNorm (PR #19): (1, 4) → (1, 4, 4)
        Once → [+1.06, -0.46, -1.47, -0.71]
       Ġupon → [+0.07, -1.45, -1.07, +0.86]
          Ġa → [+0.56, +1.21, +0.98, -1.12]
       Ġtime → [-0.48, -1.06, +0.43, -1.57]

```

**Qué entra.** «Once upon a time», ya convertida por las piezas del PR #19: cada palabra es un
vector normalizado. En la miniatura, de 4 números.

**Por qué empezamos aquí.** La atención no trabaja con palabras ni con números de token, sino
con los **vectores** que salen del Embedding y de RMSNorm. Dentro del modelo completo (PR 4) irá
justo después de esas piezas.

### Estación 1 · Consultas, claves y valores

```text
━━ Estación 1 · q_proj, k_proj, v_proj (tres Linear)
   entra: vectores (1, 4, 4)
   sale:  consultas, claves y valores, misma forma

   consultas Q (1, 4, 4) → (1, 4, 4)   «Ġtime»: [-0.02, -0.24, +0.75, +0.01]
   claves K    (1, 4, 4) → (1, 4, 4)   «Ġtime»: [-0.16, -0.23, +0.13, +1.70]
   valores V   (1, 4, 4) → (1, 4, 4)   «Ġtime»: [+0.20, +0.78, -0.16, +1.39]

```

**Qué entra.** El vector de cada palabra.

**El problema.** Para que una palabra pueda «buscar» información en las anteriores, cada
palabra tiene que hacer **tres papeles** a la vez, y para cada papel conviene un vector distinto.

**Qué hace.** Tres `Linear` distintas (las del PR #19) sacan, de cada vector, tres vectores
nuevos:
- **Consulta Q** («qué busco»): lo que esta palabra necesita saber de las anteriores.
- **Clave K** («qué ofrezco»): la etiqueta con la que esta palabra se anuncia a las demás.
- **Valor V** («qué entrego si me eligen»): la información que pasa a quien la mire.

Una analogía: es como una biblioteca. Tu consulta se compara con las etiquetas (claves) de los
libros, y de los que encajan te llevas su contenido (valores).

**Qué sale.** Tres tensores con la misma forma `(1, 4, 4)`. Por ejemplo, para «time»:
Q = `[-0.02, -0.24, +0.75, +0.01]`, K = `[-0.16, -0.23, +0.13, +1.70]` y
V = `[+0.20, +0.78, -0.16, +1.39]`.

### Estación 2 · Partir en cabezas

```text
━━ Estación 2 · rearrange "b s (h d) -> b h s d"
   entra: (1, 4, 4)
   sale:  2 cabezas de 2 números cada una

   (1, 4, 4) → (1, 2, 4, 2)   (lote, cabezas, posiciones, números por cabeza)
   Q de «Ġtime» [-0.02, -0.24, +0.75, +0.01] se reparte en: cabeza 0: [-0.02, -0.24] | cabeza 1: [+0.75, +0.01]

```

**Qué entra.** Q, K y V, con forma `(1, 4, 4)`.

**El problema.** Una palabra puede querer buscar **varias cosas a la vez**: «quién es el sujeto»,
«qué pasó antes», «dónde estamos»… Con una sola consulta solo puede buscar una.

**Qué hace.** Parte cada vector en trozos, uno por **cabeza**. La Q de «time»,
`[-0.02, -0.24, +0.75, +0.01]`, se reparte así: la cabeza 0 recibe `[-0.02, -0.24]` y la cabeza
1 recibe `[+0.75, +0.01]`. Cada cabeza hará su propia búsqueda, independiente de las demás.

**Qué sale.** Forma `(1, 2, 4, 2)` = (lote, **cabezas**, posiciones, números por cabeza). La
instrucción `"b s (h d) -> b h s d"` dice exactamente eso: el último número, `(h d)`, se separa en
cabezas `h` por números `d`, y las cabezas pasan delante. En el modelo real son 4 cabezas de 32
números.

### Estación 3 · RoPE prepara los ángulos

```text
━━ Estación 3 · RotaryPositionalEmbedding.__init__
   entra: θ=10000, 2 números por cabeza
   sale:  una tabla de ángulos: posición × pareja

   1 pareja(s) por cabeza → frecuencias (radianes por posición): [+1.00]
   posición 0 («Once»): ángulo de cada pareja [+0.00] grados
   posición 1 («Ġupon»): ángulo de cada pareja [+57.30] grados
   posición 2 («Ġa»): ángulo de cada pareja [+114.59] grados
   posición 3 («Ġtime»): ángulo de cada pareja [+171.89] grados

```

**Qué entra.** Dos datos: θ = 10.000 y cuántos números tiene cada cabeza.

**El problema.** La atención, por sí sola, **no sabe en qué orden están las palabras**. Para ella,
«dog bites man» y «man bites dog» serían lo mismo: compara vectores sin mirar su posición. Hay
que meterle la posición de alguna forma.

**Qué hace.** Prepara una tabla de **ángulos**: cuánto se girará cada pareja de números en cada
posición. En la miniatura hay una sola pareja por cabeza, que gira **1 radián (57,3°) por
posición**:

| Posición | 0 «Once» | 1 «upon» | 2 «a» | 3 «time» |
|---|---|---|---|---|
| Ángulo | 0° | 57,3° | 114,6° | 171,9° |

En el modelo real cada cabeza tiene 16 parejas, cada una con su velocidad (57,3°, 32,2°, 18,1°…
por posición). Las rápidas distinguen bien las distancias cortas y las lentas, las largas, como
las agujas de un reloj.

**Qué sale.** Las tablas de senos y cosenos de esos ángulos. Se calculan **una sola vez** al
crear la pieza: no son pesos y no se aprenden.

### Estación 4 · RoPE gira consultas y claves

```text
━━ Estación 4 · RotaryPositionalEmbedding.forward (en Q y en K)
   entra: Q y K (1, 2, 4, 2)
   sale:  los mismos vectores, girados según su posición (misma longitud)

   cabeza 0 · «Once» Q [+0.68, -0.31] → [+0.68, -0.31]   longitud 0.749 → 0.749
   cabeza 0 · «Ġupon» Q [+0.34, +0.31] → [-0.07, +0.46]   longitud 0.462 → 0.462
   cabeza 0 · «Ġa» Q [-0.08, -0.39] → [+0.39, +0.09]   longitud 0.403 → 0.403
   cabeza 0 · «Ġtime» Q [-0.02, -0.24] → [+0.06, +0.24]   longitud 0.244 → 0.244
   (los valores V no se giran: no necesitan saber la posición)

```

**Qué entra.** Las consultas y las claves de cada cabeza (los valores no).

**Qué hace.** Ve cada pareja de números como un **punto en un plano** y lo **gira** el ángulo de
su posición:
- «Once», en la posición 0, no gira (0°): `[+0.68, -0.31]` → igual.
- «upon», en la posición 1, gira 57,3°: `[+0.34, +0.31]` → `[-0.07, +0.46]`.

Fíjate en la columna «longitud»: **no cambia** (0,462 → 0,462). Girar solo cambia la
dirección, no el tamaño.

**Qué queremos lograr.** Que en la estación siguiente, al comparar una consulta con una clave, el
resultado dependa de **cuán lejos están** las dos palabras. Si las dos están giradas, la
comparación solo «ve» la **diferencia de ángulos**, es decir, la distancia. Lo comprobarás en la
estación 8.

**¿Por qué no se giran los valores?** Los valores son lo que se entrega. La posición solo sirve
para decidir **a quién** mirar, y eso se decide con consultas y claves.

### Estación 5 · Puntuar, tapar el futuro y repartir la atención

```text
━━ Estación 5 · scaled_dot_product_attention: Q·Kᵀ/√d → máscara → softmax
   entra: Q y K girados (1, 2, 4, 2)
   sale:  pesos de atención (1, 2, 4, 4): cuánto mira cada posición a cada otra

   puntuaciones Q·Kᵀ/√2: (1, 2, 4, 2) @ (1, 2, 2, 4) → (1, 2, 4, 4)

   cabeza 0 · puntuaciones (fila = quien mira, columna = a quien mira):
                  Once    Ġupon       Ġa    Ġtime
        Once     -0.92    -0.61     0.10     0.04
       Ġupon      0.39     0.06     0.19     0.06
          Ġa     -0.34    -0.36     0.19     0.06
       Ġtime      0.11    -0.05     0.13     0.04
   cabeza 0 · con máscara causal (el futuro = −∞):
                  Once    Ġupon       Ġa    Ġtime
        Once     -0.92       −∞       −∞       −∞
       Ġupon      0.39     0.06       −∞       −∞
          Ġa     -0.34    -0.36     0.19       −∞
       Ġtime      0.11    -0.05     0.13     0.04
   cabeza 0 · softmax por filas = PESOS DE ATENCIÓN (cada fila suma 1):
                  Once    Ġupon       Ġa    Ġtime
        Once      1.00     0.00     0.00     0.00
       Ġupon      0.58     0.42     0.00     0.00
          Ġa      0.27     0.27     0.46     0.00
       Ġtime      0.26     0.22     0.27     0.25

   cabeza 1 · puntuaciones (fila = quien mira, columna = a quien mira):
                  Once    Ġupon       Ġa    Ġtime
        Once     -0.34    -0.28     0.39     0.75
       Ġupon      0.19    -0.13    -0.02    -0.41
          Ġa      0.07     0.33    -0.26    -0.15
       Ġtime     -0.04    -0.29     0.21     0.08
   cabeza 1 · con máscara causal (el futuro = −∞):
                  Once    Ġupon       Ġa    Ġtime
        Once     -0.34       −∞       −∞       −∞
       Ġupon      0.19    -0.13       −∞       −∞
          Ġa      0.07     0.33    -0.26       −∞
       Ġtime     -0.04    -0.29     0.21     0.08
   cabeza 1 · softmax por filas = PESOS DE ATENCIÓN (cada fila suma 1):
                  Once    Ġupon       Ġa    Ġtime
        Once      1.00     0.00     0.00     0.00
       Ġupon      0.58     0.42     0.00     0.00
          Ġa      0.33     0.43     0.24     0.00
       Ġtime      0.24     0.18     0.31     0.27

```

**Qué entra.** Las consultas y las claves ya giradas.

**Qué hace, en 3 pasos.**
1. **Puntuar.** Compara la consulta de cada palabra con la clave de cada otra palabra: las
   multiplica número a número y suma (el mismo «parecido» que la capa de salida del PR #19).
   Divide entre √2 (√32 en el modelo real) para que las puntuaciones no crezcan demasiado con
   vectores largos. Sale una tabla de 4 × 4 por cabeza: **fila = quien mira, columna = a quien
   mira**.
2. **Tapar el futuro.** Las casillas por encima de la diagonal (una palabra mirando a otras
   **posteriores**) se ponen a **−∞**. Al predecir la palabra siguiente, el modelo no puede
   haber visto el futuro: sería hacer trampa.
3. **softmax por filas.** Cada fila se convierte en probabilidades que suman 1. Como `e^(−∞) = 0`,
   el futuro recibe peso **exactamente 0**.

**Qué sale: los pesos de atención.** Léelos por filas:
- «Once» solo puede mirarse a sí misma: `1.00`.
- «upon» mira 58 % a «Once» y 42 % a sí misma.
- «time» reparte: 26 % «Once», 22 % «upon», 27 % «a», 25 % «time».

Hoy los pesos son casi uniformes porque el modelo no ha aprendido nada. Tras entrenar, cada cabeza
aprenderá a mirar donde le sirve: una al sujeto, otra a la palabra anterior…

Fíjate en que **cada cabeza tiene su propia tabla**: la cabeza 1 reparte distinto que la 0.

### Estación 6 · Mezclar los valores

```text
━━ Estación 6 · pesos @ valores
   entra: pesos (1, 2, 4, 4) y valores (1, 2, 4, 2)
   sale:  un vector nuevo por posición y cabeza (1, 2, 4, 2)

   cabeza 0 · «Ġtime» = 0.26·V(«Once») + 0.22·V(«Ġupon») + 0.27·V(«Ġa») + 0.25·V(«Ġtime»)
       V(«Once») = [+0.70, -0.38]
       V(«Ġupon») = [-1.56, -0.89]
       V(«Ġa») = [+2.27, +0.85]
       V(«Ġtime») = [+0.20, +0.78]
     = [+0.50, +0.12]
   comprobación con scaled_dot_product_attention: True

```

**Qué entra.** Los pesos de atención y los valores.

**Qué hace.** El nuevo vector de cada palabra es la **media ponderada** de los valores de las
palabras que mira, con los pesos de la estación 5. Para «time» en la cabeza 0:

```
0.26·V(Once) + 0.22·V(upon) + 0.27·V(a) + 0.25·V(time) = [+0.50, +0.12]
```

**Qué queremos lograr.** Que la información **viaje** entre palabras. El vector de «time» ya no
habla solo de «time»: lleva mezclado lo que le entregan «Once», «upon» y «a». Esto es lo que
faltaba en el PR #19.

**Qué sale.** Forma `(1, 2, 4, 2)`: un vector nuevo por cabeza y posición.

### Estación 7 · Juntar las cabezas

```text
━━ Estación 7 · rearrange "b h s d -> b s (h d)" + output_proj
   entra: (1, 2, 4, 2)
   sale:  un vector de 4 por posición, como entró

   juntar cabezas: (1, 2, 4, 2) → (1, 4, 4)
   output_proj (Linear 4→4): (1, 4, 4) → (1, 4, 4)
   ¿MultiHeadSelfAttention de una vez da lo mismo? True

```

**Qué entra.** Los resultados de las 2 cabezas, `(1, 2, 4, 2)`.

**Qué hace.**
1. **Junta** las cabezas una al lado de la otra (`"b h s d -> b s (h d)"`), justo lo contrario de
   la estación 2: `(1, 2, 4, 2)` → `(1, 4, 4)`.
2. Una última `Linear` (`output_proj`) **mezcla** lo que encontró cada cabeza, para que sus
   hallazgos se combinen.

**Qué sale.** Un vector de 4 (128 en el modelo real) por posición: **la misma forma que entró**.
Por eso, en el bloque (PR 4), se podrá sumar al vector original.

La línea «¿de una vez da lo mismo? True» comprueba que `MultiHeadSelfAttention` hace exactamente
las estaciones 1 a 7.

### Estación 8 · Las dos propiedades que prometimos

```text
━━ Estación 8 · comprobaciones
   entra: la atención entera
   sale:  dos propiedades que tienen que cumplirse

   distancia: Q en 5 y K en 2 → -0.9907 · Q en 40 y K en 37 → -0.9907 · Q en 40 y K en 2 → +0.2652
   causal: cambio el vector de «Ġtime» → ¿las posiciones anteriores salen igual? True

```

Dos comprobaciones con números reales:

- **La distancia.** Una consulta en la posición 5 y una clave en la 2 (distancia 3) dan
  **−0,9907**. Las mismas en 40 y 37 (distancia 3 también) dan **−0,9907**, idéntico. En 40 y 2
  (distancia 38) dan +0,2652, distinto. Para la atención, lo que cuenta es **cuán lejos** están
  dos palabras, no dónde están. Es la propiedad que buscaba RoPE.
- **Causalidad.** Si cambio el vector de «time» (la última palabra), las salidas de «Once»,
  «upon» y «a» **no cambian**. Ninguna palabra mira el futuro.

### El producto

```text
PRODUCTO: (1, 4, 4) → (1, 4, 4): misma forma, pero ahora cada posición lleva
   mezclada la información de las anteriores, según los pesos de atención.
```

Misma forma que entró, pero con una diferencia enorme: cada posición lleva mezclada la
información de las **anteriores**. La predicción tras «time» ya podrá tener en cuenta que antes
iba «Once upon a».

## Lo mismo a tamaño real

Con 128 números y 4 cabezas de 32. Las matrices de atención siguen siendo de 4 × 4, porque la
frase tiene 4 palabras.

```bash
uv run python scripts/fabrica_atencion.py
```

```text
ENTRADA: 'Once upon a time' → [427, 437, 259, 396] ['Once', 'Ġupon', 'Ġa', 'Ġtime']
   Embedding + RMSNorm (PR #19): (1, 4) → (1, 4, 128)
        Once → [+1.53, +1.18, +0.24, +0.06, …]
       Ġupon → [+0.69, +0.82, -0.60, -0.35, …]
          Ġa → [-1.52, -1.14, +0.34, -0.65, …]
       Ġtime → [+1.09, +0.95, +1.26, +2.61, …]

━━ Estación 1 · q_proj, k_proj, v_proj (tres Linear)
   entra: vectores (1, 4, 128)
   sale:  consultas, claves y valores, misma forma

   consultas Q (1, 4, 128) → (1, 4, 128)   «Ġtime»: [+1.96, +1.12, +0.79, +0.25, …]
   claves K    (1, 4, 128) → (1, 4, 128)   «Ġtime»: [+1.42, -1.30, +0.14, -1.06, …]
   valores V   (1, 4, 128) → (1, 4, 128)   «Ġtime»: [-0.22, -0.17, +0.19, +1.60, …]

━━ Estación 2 · rearrange "b s (h d) -> b h s d"
   entra: (1, 4, 128)
   sale:  4 cabezas de 32 números cada una

   (1, 4, 128) → (1, 4, 4, 32)   (lote, cabezas, posiciones, números por cabeza)
   Q de «Ġtime» [+1.96, +1.12, +0.79, +0.25, …] se reparte en: cabeza 0: [+1.96, +1.12, +0.79, +0.25, …] | cabeza 1: [-0.26, +1.40, -1.15, -1.00, …] | cabeza 2: [-0.82, +0.36, -0.48, +0.61, …] | cabeza 3: [+0.58, -0.03, -0.78, +0.02, …]

━━ Estación 3 · RotaryPositionalEmbedding.__init__
   entra: θ=10000, 32 números por cabeza
   sale:  una tabla de ángulos: posición × pareja

   16 pareja(s) por cabeza → frecuencias (radianes por posición): [+1.00, +0.56, +0.32, …]
   posición 0 («Once»): ángulo de cada pareja [+0.00, +0.00, +0.00, …] grados
   posición 1 («Ġupon»): ángulo de cada pareja [+57.30, +32.22, +18.12, …] grados
   posición 2 («Ġa»): ángulo de cada pareja [+114.59, +64.44, +36.24, …] grados
   posición 3 («Ġtime»): ángulo de cada pareja [+171.89, +96.66, +54.36, …] grados

━━ Estación 4 · RotaryPositionalEmbedding.forward (en Q y en K)
   entra: Q y K (1, 4, 4, 32)
   sale:  los mismos vectores, girados según su posición (misma longitud)

   cabeza 0 · «Once» Q [+0.71, +2.15, …] → [+0.71, +2.15, …]   longitud 5.314 → 5.314
   cabeza 0 · «Ġupon» Q [+1.17, +0.03, …] → [+0.61, +1.00, …]   longitud 7.331 → 7.331
   cabeza 0 · «Ġa» Q [+0.44, -0.90, …] → [+0.64, +0.78, …]   longitud 4.516 → 4.516
   cabeza 0 · «Ġtime» Q [+1.96, +1.12, …] → [-2.10, -0.83, …]   longitud 6.572 → 6.572
   (los valores V no se giran: no necesitan saber la posición)

━━ Estación 5 · scaled_dot_product_attention: Q·Kᵀ/√d → máscara → softmax
   entra: Q y K girados (1, 4, 4, 32)
   sale:  pesos de atención (1, 4, 4, 4): cuánto mira cada posición a cada otra

   puntuaciones Q·Kᵀ/√32: (1, 4, 4, 32) @ (1, 4, 32, 4) → (1, 4, 4, 4)

   cabeza 0 · puntuaciones (fila = quien mira, columna = a quien mira):
                  Once    Ġupon       Ġa    Ġtime
        Once     -1.51    -1.45     0.13     0.12
       Ġupon      0.67    -0.13     0.90     1.52
          Ġa     -1.40    -1.33    -0.87     0.22
       Ġtime      0.88     0.52    -1.01    -1.53
   cabeza 0 · con máscara causal (el futuro = −∞):
                  Once    Ġupon       Ġa    Ġtime
        Once     -1.51       −∞       −∞       −∞
       Ġupon      0.67    -0.13       −∞       −∞
          Ġa     -1.40    -1.33    -0.87       −∞
       Ġtime      0.88     0.52    -1.01    -1.53
   cabeza 0 · softmax por filas = PESOS DE ATENCIÓN (cada fila suma 1):
                  Once    Ġupon       Ġa    Ġtime
        Once      1.00     0.00     0.00     0.00
       Ġupon      0.69     0.31     0.00     0.00
          Ġa      0.27     0.28     0.45     0.00
       Ġtime      0.52     0.36     0.08     0.05

   cabeza 1 · puntuaciones (fila = quien mira, columna = a quien mira):
                  Once    Ġupon       Ġa    Ġtime
        Once      1.36     0.66    -1.21     1.27
       Ġupon      0.57     0.15     1.26     0.32
          Ġa      1.45    -2.08    -2.12     0.85
       Ġtime     -1.30    -3.07    -0.01     0.87
   cabeza 1 · con máscara causal (el futuro = −∞):
                  Once    Ġupon       Ġa    Ġtime
        Once      1.36       −∞       −∞       −∞
       Ġupon      0.57     0.15       −∞       −∞
          Ġa      1.45    -2.08    -2.12       −∞
       Ġtime     -1.30    -3.07    -0.01     0.87
   cabeza 1 · softmax por filas = PESOS DE ATENCIÓN (cada fila suma 1):
                  Once    Ġupon       Ġa    Ġtime
        Once      1.00     0.00     0.00     0.00
       Ġupon      0.61     0.39     0.00     0.00
          Ġa      0.95     0.03     0.03     0.00
       Ġtime      0.07     0.01     0.27     0.65

━━ Estación 6 · pesos @ valores
   entra: pesos (1, 4, 4, 4) y valores (1, 4, 4, 32)
   sale:  un vector nuevo por posición y cabeza (1, 4, 4, 32)

   cabeza 0 · «Ġtime» = 0.52·V(«Once») + 0.36·V(«Ġupon») + 0.08·V(«Ġa») + 0.05·V(«Ġtime»)
       V(«Once») = [-0.67, +0.19, -1.19, -0.99, …]
       V(«Ġupon») = [-0.81, +1.63, -0.90, -1.27, …]
       V(«Ġa») = [-1.15, +0.89, +0.99, +0.78, …]
       V(«Ġtime») = [-0.22, -0.17, +0.19, +1.60, …]
     = [-0.74, +0.75, -0.85, -0.83, …]
   comprobación con scaled_dot_product_attention: True

━━ Estación 7 · rearrange "b h s d -> b s (h d)" + output_proj
   entra: (1, 4, 4, 32)
   sale:  un vector de 128 por posición, como entró

   juntar cabezas: (1, 4, 4, 32) → (1, 4, 128)
   output_proj (Linear 128→128): (1, 4, 128) → (1, 4, 128)
   ¿MultiHeadSelfAttention de una vez da lo mismo? True

━━ Estación 8 · comprobaciones
   entra: la atención entera
   sale:  dos propiedades que tienen que cumplirse

   distancia: Q en 5 y K en 2 → +6.8874 · Q en 40 y K en 37 → +6.8874 · Q en 40 y K en 2 → +7.1928
   causal: cambio el vector de «Ġtime» → ¿las posiciones anteriores salen igual? True

PRODUCTO: (1, 4, 128) → (1, 4, 128): misma forma, pero ahora cada posición lleva
   mezclada la información de las anteriores, según los pesos de atención.
```

## Resumen: cómo cambian las formas (tamaño real)

| De | A | Paso | Por qué |
|---|---|---|---|
| `(1, 4, 128)` | `(1, 4, 128)` ×3 | q_proj, k_proj, v_proj | Tres papeles para cada palabra |
| `(1, 4, 128)` | `(1, 4, 4, 32)` | partir en cabezas | 4 búsquedas de 32 números |
| `(1, 4, 4, 32)` | `(1, 4, 4, 32)` | RoPE (Q y K) | Girar no cambia la forma |
| `(1, 4, 4, 32)` × `(1, 4, 32, 4)` | `(1, 4, 4, 4)` | Q·Kᵀ | Una puntuación por pareja de posiciones, en cada cabeza |
| `(1, 4, 4, 4)` | `(1, 4, 4, 4)` | máscara + softmax | Puntuaciones → pesos (cada fila suma 1) |
| `(1, 4, 4, 4)` × `(1, 4, 4, 32)` | `(1, 4, 4, 32)` | pesos · V | Media ponderada de los valores |
| `(1, 4, 4, 32)` | `(1, 4, 128)` | juntar + output_proj | Vuelve a la forma de entrada |

## El mapa: las funciones del PR

| Estación | Función | Qué hace |
|---|---|---|
| 1 | `MultiHeadSelfAttention.__init__` | Crea q_proj, k_proj, v_proj y output_proj (4 `Linear`) |
| 1–7 | `MultiHeadSelfAttention.forward` | Encadena las estaciones 1 a 7 |
| 3 | `RotaryPositionalEmbedding.__init__` | Tabla de ángulos (senos y cosenos) |
| 4 | `RotaryPositionalEmbedding.forward` | Gira cada pareja según su posición |
| 5 | `causal_mask` | El triángulo que tapa el futuro |
| 5–6 | `scaled_dot_product_attention` | Puntuar, tapar, softmax y mezclar valores |

---

# Parte 2 — El código

## `RotaryPositionalEmbedding.__init__` · [L22](../../src/llm/model/attention.py#L22)

```python
        pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)  # 0, 2, 4, …
        frequencies = theta ** (-pair_index / head_dim)                 # (head_dim/2,)
        positions = torch.arange(max_seq_len, dtype=torch.float32)      # (max_seq_len,)
        angles = torch.outer(positions, frequencies)                    # (max_seq_len, head_dim/2)
        self.register_buffer("cos_by_position", torch.cos(angles), persistent=False)
        self.register_buffer("sin_by_position", torch.sin(angles), persistent=False)
```

- **Frecuencias:** `θ^(−0/32) = 1`, `θ^(−2/32) = 0,56`, `θ^(−4/32) = 0,32`… Cada pareja gira más
  despacio que la anterior.
- **`torch.outer`** multiplica cada posición por cada frecuencia: una tabla de ángulos de
  (posiciones × parejas).
- **`register_buffer`** guarda las tablas dentro de la capa sin convertirlas en pesos: no se
  aprenden y no se guardan en el checkpoint (`persistent=False`), porque se recalculan igual.

## `RotaryPositionalEmbedding.forward` · [L37](../../src/llm/model/attention.py#L37)

```python
        cos = self.cos_by_position[positions]
        sin = self.sin_by_position[positions]
        first_of_pair = inputs[..., 0::2]     # números 0, 2, 4, …
        second_of_pair = inputs[..., 1::2]    # números 1, 3, 5, …
        rotated_first = first_of_pair * cos - second_of_pair * sin
        rotated_second = first_of_pair * sin + second_of_pair * cos
        return torch.stack([rotated_first, rotated_second], dim=-1).flatten(-2)
```

- Busca los cosenos y senos de las posiciones pedidas (como un Embedding, pero de una tabla fija).
- `0::2` = los números en posición par y `1::2` = los impares. Así se forman las parejas (0,1),
  (2,3)…
- La fórmula del **giro de un punto** (x, y) un ángulo α: `(x·cos α − y·sin α, x·sin α + y·cos α)`.
- `stack` + `flatten` vuelve a intercalar las parejas en su sitio.

## `scaled_dot_product_attention` · [L49](../../src/llm/model/attention.py#L49)

```python
    head_dim = queries.shape[-1]
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_dim)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attention_weights = softmax(scores, dim=-1)
    return attention_weights @ values
```

- **`keys.transpose(-2, -1)`** pone las claves «de lado», de `(…, 4, 2)` a `(…, 2, 4)`, para que
  `@` compare **cada** consulta con **cada** clave de una vez. El resultado es `(…, 4, 4)`.
- **`/ math.sqrt(head_dim)`**: con vectores de 32 números, la suma de 32 productos tiende a ser
  grande. Si las puntuaciones son muy grandes, softmax da casi todo a una sola palabra y el modelo
  aprende mal. Dividir por √32 las mantiene en una escala razonable.
- **`masked_fill(~mask, -inf)`**: `~` invierte la máscara (True ↔ False), así que se rellenan con
  −∞ las casillas **prohibidas**.
- **`softmax(…, dim=-1)`**: por filas, con nuestro softmax del PR #19.
- **`attention_weights @ values`**: la media ponderada de la estación 6, para todas las posiciones
  a la vez.

## `causal_mask` · [L70](../../src/llm/model/attention.py#L70)

```python
    return torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=device).tril()
```

Una tabla de True de 4 × 4, y `.tril()` (*triangle lower*) deja solo el triángulo de abajo,
diagonal incluida. Fila *i* = posición *i*: puede mirar las columnas 0…*i*.

## `MultiHeadSelfAttention` · [L75](../../src/llm/model/attention.py#L75)

```python
    def __init__(self, d_model, num_heads, rope=None):
        if d_model % num_heads != 0:
            raise ValueError(...)
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)

    def forward(self, inputs, positions=None):
        queries = rearrange(self.q_proj(inputs), "b s (h d) -> b h s d", h=self.num_heads)
        keys = rearrange(self.k_proj(inputs), "b s (h d) -> b h s d", h=self.num_heads)
        values = rearrange(self.v_proj(inputs), "b s (h d) -> b h s d", h=self.num_heads)
        if self.rope is not None:
            queries = self.rope(queries, positions)
            keys = self.rope(keys, positions)
        mixed = scaled_dot_product_attention(queries, keys, values, causal_mask(sequence_length, inputs.device))
        return self.output_proj(rearrange(mixed, "b h s d -> b s (h d)"))
```

- **El error:** si 128 no se pudiera repartir entre las cabezas (por ejemplo, 130 entre 4),
  avisa enseguida.
- **`rearrange`** (de la librería *einops*) cambia la forma usando un **texto que la describe**.
  `"b s (h d) -> b h s d"` se lee: «tengo lote, posiciones y un último eje que en realidad son
  cabezas × números; ponme las cabezas delante». Es más legible que encadenar `view` y `transpose`.
- El resto son las estaciones 1 a 7 en orden.
