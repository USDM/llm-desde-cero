# Recorrido — TK-transformer-2: las capas básicas

> Código: [`src/llm/model/layers.py`](../../src/llm/model/layers.py) · Issue #12 · Ficha: [Modelo Transformer](../sistema/infraestructura/modelo-transformer.md)

**La idea en una imagen.** Un Transformer está hecho con muy pocas piezas que se repiten. Este PR
construye las cinco más pequeñas:

- **Embedding**: el diccionario que convierte cada número en un vector de 128 números.
- **Linear**: la multiplicación por una matriz de pesos, la operación que más se repite.
- **RMSNorm**: pone cada vector a una «escala» parecida.
- **SwiGLU**: el «taller» donde se procesa cada posición.
- **softmax**: convierte puntuaciones en probabilidades.

Con estas cinco piezas ya se puede pasar una frase de números a probabilidades. Solo falta la
atención (PR 3), que es la que permite que las palabras se miren entre sí.

---

# Parte 1 — La fábrica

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

## La salida real

```bash
uv run python scripts/fabrica_capas.py
uv run python scripts/fabrica_capas.py "tu frase"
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
        ej. [-0.202, +0.026, -0.248, +0.060, …] → [-0.091, +0.013, -0.109, +0.031, …]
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

## Qué mirar: sigue las formas

| De | A | Por qué cambia |
|---|---|---|
| `(1, 4)` | `(1, 4, 128)` | Embedding: cada uno de los 4 números se convierte en un vector de 128 |
| `(1, 4, 128)` | `(1, 4, 128)` | RMSNorm no cambia la forma: solo la escala (RMS de 0,92–1,09 → exactamente 1,0) |
| `(1, 4, 128)` | `(1, 4, 384)` | w1 y w3 **ensanchan** cada vector a 384, el «espacio de trabajo» de SwiGLU |
| `(1, 4, 384)` | `(1, 4, 128)` | w2 lo devuelve a 128 |
| `(1, 4, 128)` | `(1, 4, 10000)` | La capa de salida da una puntuación a cada una de las 10.000 piezas |
| `(1, 4, 10000)` | `(1, 4, 10000)` | softmax no cambia la forma: convierte puntuaciones en probabilidades que suman 1 |

El primer número de cada forma (el **lote**) y el segundo (las **posiciones**) nunca cambian:
estas capas tratan cada posición por separado. Solo cambia el **último**.

Otros detalles:

- **Estación 1:** el vector de «Once» es **exactamente** la fila 427 de la tabla. Un embedding no
  calcula nada: busca.
- **Estación 3:** `silu` deja casi igual los positivos (+0,026 → +0,013) y aplasta los negativos
  hacia 0 (−0,248 → −0,109).
- **Estación 5:** sin entrenar, las tres «más probables» tras «time» son `mommies`, `cereal` y
  `fet`, todas con ≈ 0,0001 = 1/10.000. El modelo todavía no sabe nada: reparte la probabilidad
  casi por igual.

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
