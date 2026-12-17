# Recorrido — TK-transformer-2: las capas básicas

> Código: [`src/llm/model/layers.py`](../../src/llm/model/layers.py) · PR #19 · Issue #12 · Ficha: [Modelo Transformer](../sistema/infraestructura/modelo-transformer.md)

---

# Parte 1 — La fábrica

## Antes de empezar: ¿qué queremos lograr al final?

El modelo recibe una frase y, **para cada posición, tiene que decir qué palabra viene
después**:

| Posición | Ha leído hasta aquí | Debería predecir |
|---|---|---|
| 0 | «Once» | « upon» |
| 1 | «Once upon» | « a» |
| 2 | «Once upon a» | « time» |
| 3 | «Once upon a time» | «,» |

Su respuesta, para cada posición, es una **probabilidad para cada una de las 10.000 piezas** del
vocabulario. Por eso el producto final tiene forma `(1, 4, 10000)`: 1 frase, 4 posiciones y
10.000 probabilidades en cada una.

Todo lo que pasa en medio sirve para llegar ahí. Este PR construye las piezas de ese camino
**excepto la atención** (PR 3). Hoy los pesos son al azar: lo que importa es entender **qué
hace cada pieza y por qué**, no acertar.

## Las palabras que vas a ver

| Término | Qué es | Ejemplo |
|---|---|---|
| **Tensor** | Una tabla de números con cualquier número de dimensiones: una lista (1 dimensión), una tabla (2), varias tablas apiladas (3)… | `[427, 437, 259, 396]` |
| **Forma** | Cuántos números hay en cada dimensión | `(1, 4, 128)` = 1 frase × 4 posiciones × 128 números |
| **Lote** | Cuántas frases se procesan a la vez. Hoy 1; al entrenar, 32 | el primer número de la forma |
| **Posición** | El lugar de cada token en la frase | 0 = «Once», 1 = «upon»… |
| **Vector** | La lista de números que representa una palabra en una posición | `[+0.12, -0.61, -0.25, +1.17]` |
| **d_model** | Cuántos números tiene cada vector | 128 (4 en la miniatura) |
| **Peso / parámetro** | Un número que el modelo **aprende**. Empieza al azar; entrenar = ajustarlos | la tabla de Embedding son 10.000 × 128 pesos |
| **Puntuación (logit)** | Un número sin límites que el modelo da a cada palabra candidata. Más alto = le gusta más | `+2.3`, `-0.7` |
| **Probabilidad** | Entre 0 y 1; todas las de una posición suman 1 | `0.0001` |

## La fábrica en miniatura

Para que se vean **todos** los números, la miniatura usa vectores de **4** números en vez de
128, y un taller (SwiGLU) de **6** en vez de 384. Las operaciones son exactamente las mismas;
solo cambia el tamaño.

```bash
uv run python scripts/fabrica_capas.py --mini
uv run python scripts/fabrica_capas.py --mini "tu frase"
```

### Estación 0 · Pesos iniciales al azar

```text
━━ Estación 0 · truncated_normal_parameter (la usan Linear y Embedding)
   entra: una forma y una desviación
   sale:  un tensor de pesos al azar, recortado

   forma (400, 600) · media -0.0002 · desviación 0.0493 · máximo |0.1500| ≤ 3·0,05 = 0,15

```

**Qué entra.** Una forma (cuántos números queremos y cómo ordenados) y una «desviación» (cuánto
pueden alejarse de 0).

**Por qué hace falta.** Todas las capas tienen **pesos**: los números que el modelo aprenderá.
Antes de aprender hay que darles un valor inicial. ¿Por qué al azar y no todos a 0?
- Si todos los pesos fueran iguales, todas las «neuronas» de una capa calcularían lo mismo y
  aprenderían lo mismo: sería como tener una sola. El azar hace que cada una empiece distinta.
- ¿Por qué pequeños? Si empezaran grandes, los números se dispararían al multiplicarse capa tras
  capa.

**Qué hace.** Saca números de una campana de Gauss centrada en 0 y **recorta** los que se pasan
de 3 desviaciones, para que ninguno empiece extremo por mala suerte.

**Qué sale.** Una tabla de pesos. En la salida: media ≈ 0, desviación ≈ 0,05 y ninguno pasa de 0,15.

### La entrada

```text
ENTRADA: 'Once upon a time'
   tokenizador (fase 1) → [427, 437, 259, 396]  ['Once', 'Ġupon', 'Ġa', 'Ġtime']
   forma (1, 4) = (lote, posiciones)

```

**Qué entra.** La frase «Once upon a time».

**Por qué así.** El modelo solo sabe hacer cuentas, así que primero el tokenizador de la fase 1
la convierte en números: `[427, 437, 259, 396]`, uno por pieza.

**La forma `(1, 4)`** quiere decir **1 frase con 4 posiciones**. El 1 es el **lote**: cuando
entrenemos meteremos 32 frases a la vez y será `(32, 128)`.

### Estación 1 · Embedding: de número a vector

```text
━━ Estación 1 · Embedding(10000, 4)
   entra: números (1, 4)
   sale:  un vector de 4 por posición

   peso de la tabla: (10000, 4)
   (1, 4) → (1, 4, 4)
   «Once» → fila 427 de la tabla: [+0.12, -0.61, -0.25, +1.17]
   ¿es exactamente la fila? True
   vector de cada posición:
       Once → [+0.12, -0.61, -0.25, +1.17]
      Ġupon → [+1.83, -0.21, +1.17, +0.39]
         Ġa → [+0.85, -0.21, +1.24, -1.06]
      Ġtime → [-0.67, +1.12, +0.92, -0.28]

```

**Qué entra.** Los 4 números, forma `(1, 4)`.

**El problema.** Un número de token no significa nada por sí mismo. 427 («Once») y 428 pueden
ser palabras sin ninguna relación, y sumar o comparar esos números no tiene sentido. El modelo
necesita una forma de representar cada palabra con la que **sí se pueda calcular**.

**Qué hace.** Tiene una **tabla** de 10.000 filas, una por pieza del vocabulario, y cada fila
es un vector (aquí de 4 números; en el modelo real, de 128). El número del token dice **qué fila
copiar**: el 427 copia la fila 427. No hace cuentas: solo busca.

**Qué queremos lograr.** Que cada palabra tenga unas «coordenadas» en un espacio de
significados. Hoy son al azar. Al entrenar, el modelo irá moviendo las filas para que palabras
que aparecen en contextos parecidos («dog» y «cat», «happy» y «glad») acaben con vectores
parecidos.

**Qué sale.** Forma `(1, 4, 4)`: 1 frase, 4 posiciones, 4 números por posición. En la salida,
«Once» es ahora `[+0.12, -0.61, -0.25, +1.17]`.

### Estación 2 · RMSNorm: todos al mismo tamaño

```text
━━ Estación 2 · RMSNorm(4)
   entra: vectores (1, 4, 4)
   sale:  los mismos vectores, con RMS ≈ 1

   (1, 4, 4) → (1, 4, 4)
   RMS de cada posición antes:   [0.676, 1.107, 0.927, 0.811]
   RMS de cada posición después: [1.0, 1.0, 1.0, 1.0]
   vectores normalizados:
       Once → [+0.18, -0.91, -0.37, +1.73]
      Ġupon → [+1.65, -0.19, +1.05, +0.35]
         Ġa → [+0.91, -0.23, +1.34, -1.14]
      Ġtime → [-0.83, +1.38, +1.13, -0.34]

```

**Qué entra.** Los 4 vectores. Fíjate en su RMS («tamaño típico» de sus números): van de 0,68
a 1,11. Cada uno tiene un tamaño distinto.

**El problema.** El modelo apila muchas capas. Si un vector es grande, al multiplicarlo por pesos
sale más grande, y capa tras capa puede dispararse, o al revés, apagarse hasta casi 0. Además,
entrenar se vuelve inestable si los tamaños cambian mucho.

**Qué hace.** Divide cada vector por su RMS. «Once» tenía RMS 0,676:
`[+0.12, -0.61, -0.25, +1.17] ÷ 0,676 = [+0.18, -0.91, -0.37, +1.73]`. Después multiplica por un
peso aprendido (hoy vale 1, así que no cambia nada).

**Qué queremos lograr.** Que todos los vectores tengan **el mismo tamaño (RMS = 1)** sin perder
su **dirección**. Las proporciones entre sus números se mantienen: el −0,91 sigue siendo unas
5 veces el +0,18, y eso es lo que el vector «significa».

**Qué sale.** La misma forma `(1, 4, 4)`, con RMS 1,0 en cada posición.

### Estación 3 · SwiGLU: el taller de cada palabra

```text
━━ Estación 3 · SwiGLU(4, 6) → Linear w1, silu, Linear w3, Linear w2
   entra: vectores (1, 4, 4)
   sale:  vectores procesados, misma forma

   w1 (Linear 4→6): (1, 4, 4) → (1, 4, 6)   pesos (6, 4)
   silu:                (1, 4, 6) → (1, 4, 6)
        ej. «Once»: [+0.43, +0.73, -0.47, +0.12, +0.27, -1.64] → [+0.26, +0.50, -0.18, +0.07, +0.15, -0.27]
   w3 (Linear 4→6): (1, 4, 4) → (1, 4, 6)   (la «puerta»)
   silu(w1) ⊙ w3:       (1, 4, 6) ⊙ (1, 4, 6) → (1, 4, 6)
   w2 (Linear 6→4): (1, 4, 6) → (1, 4, 4)
   ¿SwiGLU de una vez da lo mismo? True
   «Once» paso a paso:
     entra             [+0.18, -0.91, -0.37, +1.73]
     w1                [+0.43, +0.73, -0.47, +0.12, +0.27, -1.64]
     silu(w1)          [+0.26, +0.50, -0.18, +0.07, +0.15, -0.27]
     w3 (puerta)       [-0.18, -0.12, -0.03, -0.24, -0.41, -0.50]
     silu(w1) × w3     [-0.05, -0.06, +0.00, -0.02, -0.06, +0.13]
     w2 (sale)         [-0.07, -0.13, +0.05, +0.09]

```

**Qué entra.** El vector normalizado de cada palabra.

**El problema.** Hasta ahora solo hemos buscado y reescalado. El modelo necesita **combinar**
los números de cada vector para sacar rasgos nuevos, por ejemplo «esto es un nombre de
persona» o «esto va en plural». SwiGLU es el **taller** donde se hace.

**Qué hace, en 4 pasos** (mira «Once» paso a paso en la salida):
1. **w1 ensancha** de 4 a 6 números (de 128 a 384 en el modelo real). Cada número nuevo es una
   **mezcla** de los 4 de entrada, cada uno multiplicado por un peso y sumados. Más números = más
   espacio para rasgos.
2. **silu** deja casi intactos los positivos (+0,43 → +0,26) y aplasta los negativos hacia 0
   (−1,64 → −0,27). Sin este paso, varias multiplicaciones seguidas equivaldrían a una sola, y
   el modelo solo podría aprender relaciones «en línea recta». silu le permite aprender cosas del
   tipo «si pasa esto, entonces aquello».
3. **w3, la puerta**, calcula otras 6 mezclas. Se multiplican número a número con las del paso
   2: donde la puerta vale casi 0, ese rasgo se apaga; donde vale mucho, pasa amplificado.
4. **w2 resume** de 6 a 4 para volver al tamaño de partida. Así el resultado podrá sumarse al
   vector original dentro del bloque (PR 4).

**Qué sale.** La misma forma `(1, 4, 4)`. Es el vector «procesado» de cada palabra: `«Once» →
[-0.07, -0.13, +0.05, +0.09]`.

### Estación 4 · Linear de salida: una puntuación por palabra posible

```text
━━ Estación 4 · Linear(4, 10000) — la capa de salida
   entra: vectores (1, 4, 4)
   sale:  una puntuación (logit) por cada pieza del vocabulario

   (1, 4, 4) → (1, 4, 10000)   pesos (10000, 4)

```

**Qué entra.** El vector procesado de cada posición: 4 números (128 en el modelo real).

**El problema.** Al final queremos opinar sobre **cada una de las 10.000 piezas** posibles: ¿es
«time» la siguiente? ¿es «dog»? ¿es «.»? Con 4 números no tenemos 10.000 opiniones.

**Qué hace.** Es otra `Linear`, pero de 4 a 10.000. Tiene una fila de pesos por cada pieza del
vocabulario, y la puntuación de una pieza es lo mucho que el vector «se parece» a su fila (se
multiplican número a número y se suman).

**Qué sale.** Forma `(1, 4, 10000)`: **para cada una de las 4 posiciones, 10.000 puntuaciones**.
Se llaman *logits*. Pueden ser cualquier número, también negativo: todavía no son probabilidades.

### Estación 5 · softmax: de puntuaciones a probabilidades

```text
━━ Estación 5 · softmax(dim=-1)
   entra: puntuaciones (1, 4, 10000)
   sale:  probabilidades: cada posición suma 1

   (1, 4, 10000) → (1, 4, 10000)
   suma por posición: [1.0, 1.0, 1.0, 1.0]
   tras «Ġtime», las 3 más probables: 'Ġwatch' 0.00010, 'ĠZoey' 0.00010, 'ince' 0.00010
   (sin entrenar: todas rondan 1/10000 = 0,0001; la elección es aleatoria)

   números enormes [1000.0, 1001.0, 1002.0] → [0.09, 0.2447, 0.6652]   (exp(1000) desbordaría; restar el máximo lo evita)

```

**Qué entra.** Las 10.000 puntuaciones de cada posición.

**El problema.** Queremos **probabilidades**: números entre 0 y 1 que sumen 1. Las puntuaciones
no lo son: hay negativas y no suman nada en particular.

**Qué hace.**
1. Eleva *e* a cada puntuación (`e^x`). Todo pasa a ser positivo, y las diferencias se
   amplifican: una puntuación un poco más alta se convierte en bastante más probable.
2. Divide cada una por la suma de todas. Ahora suman 1.

Antes resta la puntuación más alta, un truco para no desbordarse que no cambia el resultado. Lo
ves con `[1000, 1001, 1002]`.

**Qué sale.** La respuesta final del modelo. Para cada posición, la probabilidad de cada pieza
de ser **la siguiente**. Sin entrenar, todas valen ≈ 1/10.000 = 0,0001, y por eso las «más
probables» tras «time» (`watch`, `Zoey`, `ince`) salen al azar. Al entrenar (PR 6), tras «Once
upon a» la probabilidad de « time» subirá muchísimo.

### El producto, y lo que falta

```text
PRODUCTO: (1, 4) números → (1, 4, 10000) probabilidades
   (falta la atención: hoy cada posición se procesa sola, sin mirar a las demás)
```

**Lo que falta, y es lo más importante.** Fíjate en que cada posición ha viajado **sola**. La
predicción que sale de «time» solo ha visto la palabra «time»: no sabe que antes iba «Once upon
a». Por eso, sin el PR 3, el modelo nunca podría saber que después de «Once upon a time» suele
venir una coma. La **atención** es la pieza que deja que cada palabra mire a las anteriores.

## Lo mismo a tamaño real

Igual que la miniatura, con los tamaños del modelo de verdad (128 y 384). Ya no caben todos los
números, así que solo se muestran los primeros de cada vector.

```bash
uv run python scripts/fabrica_capas.py
```

```text
━━ Estación 0 · truncated_normal_parameter (la usan Linear y Embedding)
   entra: una forma y una desviación
   sale:  un tensor de pesos al azar, recortado

   forma (400, 600) · media -0.0002 · desviación 0.0493 · máximo |0.1500| ≤ 3·0,05 = 0,15

ENTRADA: 'Once upon a time'
   tokenizador (fase 1) → [427, 437, 259, 396]  ['Once', 'Ġupon', 'Ġa', 'Ġtime']
   forma (1, 4) = (lote, posiciones)

━━ Estación 1 · Embedding(10000, 128)
   entra: números (1, 4)
   sale:  un vector de 128 por posición

   peso de la tabla: (10000, 128)
   (1, 4) → (1, 4, 128)
   «Once» → fila 427 de la tabla: [-1.712, -0.704, -0.454, -0.601, …]
   ¿es exactamente la fila? True

━━ Estación 2 · RMSNorm(128)
   entra: vectores (1, 4, 128)
   sale:  los mismos vectores, con RMS ≈ 1

   (1, 4, 128) → (1, 4, 128)
   RMS de cada posición antes:   [0.919, 1.015, 1.094, 0.834]
   RMS de cada posición después: [1.0, 1.0, 1.0, 1.0]

━━ Estación 3 · SwiGLU(128, 384) → Linear w1, silu, Linear w3, Linear w2
   entra: vectores (1, 4, 128)
   sale:  vectores procesados, misma forma

   w1 (Linear 128→384): (1, 4, 128) → (1, 4, 384)   pesos (384, 128)
   silu:                (1, 4, 384) → (1, 4, 384)
        ej. «Once»: [-0.202, +0.026, -0.248, +0.060, …] → [-0.091, +0.013, -0.109, +0.031, …]
   w3 (Linear 128→384): (1, 4, 128) → (1, 4, 384)   (la «puerta»)
   silu(w1) ⊙ w3:       (1, 4, 384) ⊙ (1, 4, 384) → (1, 4, 384)
   w2 (Linear 384→128): (1, 4, 384) → (1, 4, 128)
   ¿SwiGLU de una vez da lo mismo? True

━━ Estación 4 · Linear(128, 10000) — la capa de salida
   entra: vectores (1, 4, 128)
   sale:  una puntuación (logit) por cada pieza del vocabulario

   (1, 4, 128) → (1, 4, 10000)   pesos (10000, 128)

━━ Estación 5 · softmax(dim=-1)
   entra: puntuaciones (1, 4, 10000)
   sale:  probabilidades: cada posición suma 1

   (1, 4, 10000) → (1, 4, 10000)
   suma por posición: [1.0, 1.0, 1.0, 1.0]
   tras «Ġtime», las 3 más probables: 'Ġmommies' 0.00012, 'Ġcereal' 0.00012, 'Ġfet' 0.00012
   (sin entrenar: todas rondan 1/10000 = 0,0001; la elección es aleatoria)

   números enormes [1000.0, 1001.0, 1002.0] → [0.09, 0.2447, 0.6652]   (exp(1000) desbordaría; restar el máximo lo evita)

PRODUCTO: (1, 4) números → (1, 4, 10000) probabilidades
   (falta la atención: hoy cada posición se procesa sola, sin mirar a las demás)
```

## Resumen: cómo cambian las formas

| De | A | Pieza | Por qué cambia |
|---|---|---|---|
| `(1, 4)` | `(1, 4, 128)` | Embedding | Cada número se convierte en un vector de 128 |
| `(1, 4, 128)` | `(1, 4, 128)` | RMSNorm | No cambia la forma, solo el tamaño de los números (RMS → 1) |
| `(1, 4, 128)` | `(1, 4, 384)` | SwiGLU: w1 y w3 | Ensanchan: más espacio para rasgos |
| `(1, 4, 384)` | `(1, 4, 128)` | SwiGLU: w2 | Resume y vuelve al tamaño de partida |
| `(1, 4, 128)` | `(1, 4, 10000)` | Linear de salida | Una puntuación por cada palabra posible |
| `(1, 4, 10000)` | `(1, 4, 10000)` | softmax | No cambia la forma: puntuaciones → probabilidades |

Los dos primeros números (lote y posiciones) **nunca cambian**: estas piezas tratan cada posición
por separado. Solo cambia el último.

## El mapa: las funciones del PR

| Estación | Función | Qué hace |
|---|---|---|
| 0 | `truncated_normal_parameter` | Crea pesos al azar, recortados (la usan Linear y Embedding) |
| 1 | `Embedding.__init__` / `forward` | Número → fila de la tabla |
| 2 | `RMSNorm.__init__` / `forward` | Normaliza cada vector |
| 3 | `SwiGLU.__init__` / `forward` | Procesa cada posición (usa 3 `Linear` y `silu`) |
| 3 | `Linear.__init__` / `forward` | x · Wᵀ |
| 3 | `silu` | x · sigmoide(x) |
| 4 | `Linear` (capa de salida) | Vector → una puntuación por pieza del vocabulario |
| 5 | `softmax` | Puntuaciones → probabilidades |

---

## Preguntas frecuentes

Dudas que salieron al revisar este PR.

**¿Los vectores del Embedding son al azar?** Sí: cada uno de los n números de cada fila sale al
azar de una campana de Gauss (media 0, desviación 1, recortada a ±3). Pero el azar se usa **una
sola vez**, al crear el modelo. Después, cada palabra recibe **siempre su misma fila**: «Once» en
la posición 0 y en la 2 da exactamente el mismo vector. El entrenamiento irá moviendo esas filas.

**En SwiGLU, ¿quién decide qué operaciones se hacen y por cuánto se multiplica?** Hay tres niveles:

| Qué | Quién lo decide | Cuándo |
|---|---|---|
| Las operaciones y su orden (ensanchar, silu, puerta, resumir) | Investigadores, por experimentos (Shazeer, 2020) | Al diseñar la arquitectura: está en el código |
| El tamaño (128 → 384 → 128) | Nosotros (hiperparámetro) | Antes de entrenar |
| Por cuánto se multiplica cada número (los pesos) | El modelo, aprendiendo | Durante el entrenamiento |

**¿w1, w2 y w3 multiplican por escalares?** No: son **matrices**. Cada número que sale es una
**mezcla de todos** los que entran: `0.18·(−0.56) + (−0.91)·0.05 + (−0.37)·0.39 + 1.73·0.42 = 0.43`.
`w2` tampoco recorta: mezcla 6 números en 4. Lo único que va **número a número** es silu y la
multiplicación por la puerta.

**¿Qué es silu?** `x × sigmoide(x)`: cada número decide cuánto de sí mismo deja pasar. Los
positivos pasan casi enteros (+3 → +2,86) y los negativos se aplastan hacia 0 (−3 → −0,14). Sin
este paso, apilar capas no serviría de nada: dos multiplicaciones por matrices seguidas
equivalen a una sola. silu permite aprender reglas del tipo «si… entonces…».

**¿Qué hace la capa de salida (estación 4)?** Tiene una fila por cada una de las 10.000 palabras.
La puntuación de una palabra es el «parecido» entre el vector y su fila. Al entrenar, el vector
de «Once» acabará apuntando hacia la fila de « upon». Es la capa más grande: 1.280.000 pesos.

**¿En qué se basa softmax?** Solo en las puntuaciones: la probabilidad es proporcional a
`e^puntuación`. Lo que cuenta es la **diferencia**: cada punto de ventaja hace a una palabra 2,7
veces más probable. No tiene pesos ni aprende: solo traduce. Sin entrenar, todas las puntuaciones
≈ 0, así que todas las probabilidades ≈ 1/10.000.

---

# Parte 2 — El código

## `truncated_normal_parameter` · [L16](../../src/llm/model/layers.py#L16)

```python
def truncated_normal_parameter(shape, standard_deviation):
    weights = torch.empty(shape)
    limit = 3.0 * standard_deviation
    nn.init.trunc_normal_(weights, mean=0.0, std=standard_deviation, a=-limit, b=limit)
    return nn.Parameter(weights)
```

- Crea un tensor vacío y lo rellena con números de una campana de Gauss centrada en 0,
  **recortada** a ±3 desviaciones, para que ningún peso empiece extremo por mala suerte.
- `nn.Parameter` marca el tensor como **aprendible**: PyTorch calculará su gradiente y el
  optimizador lo irá ajustando.
- `nn.init.trunc_normal_` es una utilidad de PyTorch y está permitida: rellenar números al azar no
  es parte de lo que queremos aprender. La regla prohíbe capas y funciones del modelo.

## `Linear` · [L27](../../src/llm/model/layers.py#L27)

```python
class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        standard_deviation = math.sqrt(2.0 / (in_features + out_features))
        self.weight = truncated_normal_parameter((out_features, in_features), standard_deviation)

    def forward(self, inputs):
        return inputs @ self.weight.T
```

- **Peso** de forma `(salida, entrada)`. Para 128→384 es `(384, 128)`.
- **Desviación** `√(2/(entrada+salida))`: con este tamaño, los vectores salen con una «energía»
  parecida a la de entrada. Si fuera mayor, los números crecerían capa tras capa; si fuera menor,
  se irían apagando.
- **`forward`**: `@` multiplica matrices. `inputs` es `(…, 128)` y `weight.T` es `(128, 384)`,
  así que el resultado es `(…, 384)`. Las dimensiones de delante (lote, posiciones) se repiten
  solas.
- **Sin sesgo** (`+ b`), como en Llama.

## `Embedding` · [L45](../../src/llm/model/layers.py#L45)

```python
        self.weight = truncated_normal_parameter((num_embeddings, embedding_dim), standard_deviation=1.0)

    def forward(self, token_ids):
        return self.weight[token_ids]
```

- Una tabla de `(10000, 128)`: una fila por pieza del vocabulario.
- `self.weight[token_ids]`: indexar con números **copia esas filas**. `(1, 4)` → `(1, 4, 128)`.
- Al entrenar, las filas de palabras que aparecen en contextos parecidos acabarán pareciéndose.
  Ahí está el «significado».

## `RMSNorm` · [L60](../../src/llm/model/layers.py#L60)

```python
    def forward(self, inputs):
        input_dtype = inputs.dtype
        inputs_in_float32 = inputs.to(torch.float32)
        root_mean_square = torch.sqrt(inputs_in_float32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = inputs_in_float32 / root_mean_square
        return (normalized * self.weight).to(input_dtype)
```

1. Pasa a `float32` (precisión completa) por si llegan números de menor precisión.
2. **RMS** = raíz de la media de los cuadrados de los 128 números de cada vector.
   `keepdim=True` deja la forma `(…, 1)` para poder dividir cada vector por su propio número.
3. Divide: ahora todos los vectores tienen RMS = 1 (lo viste en la estación 2).
4. Multiplica por `weight`, un peso aprendido por cada una de las 128 dimensiones. Empieza en 1 y
   el modelo aprende a reescalar lo que le convenga.
5. Devuelve el tipo de entrada.

`eps` (0,00001) evita dividir por cero si un vector fuera todo ceros.

**¿Para qué sirve?** El modelo apila muchas capas. Sin normalizar, los números pueden crecer o
encogerse capa a capa hasta volverse inmanejables.

## `softmax` · [L81](../../src/llm/model/layers.py#L81)

```python
def softmax(inputs, dim):
    shifted = inputs - inputs.max(dim=dim, keepdim=True).values
    exponentials = torch.exp(shifted)
    return exponentials / exponentials.sum(dim=dim, keepdim=True)
```

- La idea: `e^x` vuelve positiva cualquier puntuación, y dividir por la suma hace que todo sume 1.
- **El truco de restar el máximo:** `e^(x−m) / Σe^(x−m)` = `e^x / Σe^x`, porque el factor `e^(−m)`
  se cancela arriba y abajo. Pero `e^1000` es infinito para el ordenador, mientras que `e^(1000−1002)`
  es un número normal. Lo viste al final de la estación 5.

## `silu` · [L92](../../src/llm/model/layers.py#L92)

```python
def silu(inputs):
    sigmoid = 1.0 / (1.0 + torch.exp(-inputs))
    return inputs * sigmoid
```

La sigmoide va de 0 (números muy negativos) a 1 (muy positivos). Multiplicar `x` por ella deja
pasar los positivos casi enteros y apaga suavemente los negativos. Es la «no linealidad»: sin ella,
apilar capas `Linear` equivaldría a una sola `Linear`.

## `SwiGLU` · [L98](../../src/llm/model/layers.py#L98)

```python
        self.w1 = Linear(d_model, d_ff)
        self.w3 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)

    def forward(self, inputs):
        activated = silu(self.w1(inputs))    # (…, 384)
        gate = self.w3(inputs)                # (…, 384)
        return self.w2(activated * gate)      # (…, 128)
```

- Dos caminos en paralelo desde el mismo vector: `w1` + `silu`, y `w3`, que es la «puerta».
- Se **multiplican elemento a elemento** (`⊙`): la puerta decide cuánto de cada una de las 384
  señales deja pasar.
- `w2` devuelve el resultado a 128.
- **¿Por qué 384?** La regla de Llama es d_ff ≈ 8/3 · d_model. 8/3 · 128 ≈ 341, redondeado al
  múltiplo de 64 más cercano: 384. Con tres matrices en vez de dos, se usa 8/3 en vez del 4
  clásico para que el número de parámetros sea parecido.
