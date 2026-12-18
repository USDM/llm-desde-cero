# Recorrido — TK-transformer-4: el modelo completo

> 🎬 **Explicación visual principal**: [`docs/visual/modelo.html`](../visual/modelo.html), una página con scroll por bloques:
> diccionario de ideas con dibujo y cada paso con qué es · por qué · para qué · entrada → salida · cómo (animado).
> Se regenera con `uv run python scripts/visual_modelo.py ["tu frase"]`.
>
> Código: [`src/llm/model/transformer.py`](../../src/llm/model/transformer.py) · Issue #14 · Ficha: [Modelo Transformer](../sistema/infraestructura/modelo-transformer.md)

---

# Parte 1 — La fábrica

## ¿Qué queremos lograr?

Conectar todas las piezas de los PRs #19 y #20 en orden. Entran los números de una frase y sale,
**en cada posición**, un porcentaje para cada una de las 10.000 palabras posibles: la apuesta del
modelo por la palabra siguiente.

## Palabras nuevas

| Término | Qué es |
|---|---|
| **Bloque** | Paquete fijo: RMSNorm → atención → sumar, y RMSNorm → SwiGLU → sumar. Entra y sale la misma forma |
| **Atajo residual** | `sale = entra + corrección`: cada pieza **suma** una corrección en vez de reemplazar el vector |
| **Pre-norm** | Cada pieza recibe una copia normalizada, pero la suma se hace sobre el vector original |
| **Apilar bloques** | La salida de un bloque es la entrada del siguiente; cada uno con sus propios pesos |
| **Parámetro** | Cada número que el modelo aprende |
| **Contexto** | El máximo de palabras que el modelo lee de una vez (128) |

## El mapa: las funciones del PR

| Estación | Función | Qué hace |
|---|---|---|
| 1 | `TransformerLM.__init__` | Crea Embedding, la tabla de RoPE compartida, los bloques, la RMSNorm final y la capa de salida |
| 1–7 | `TransformerLM.forward` | Comprueba el contexto y encadena todo |
| 2–3 | `TransformerBlock.__init__` / `forward` | Las dos mitades con sus atajos |
| — | `check_heads_divide_model` | Error claro si las cabezas no reparten d_model |
| 7 | `count_parameters` / `expected_parameter_count` | Cuenta los parámetros con el código y con la fórmula |

## En miniatura (4 números, 2 cabezas, 2 bloques)

```bash
uv run python scripts/fabrica_modelo.py --mini
```

```text
MODELO: d_model=4, 2 cabezas, 2 bloques, d_ff=6, vocabulario 10000
ENTRADA: 'Once upon a time' → [427, 437, 259, 396] ['Once', ' upon', ' a', ' time']   forma (1, 4)

━━ Estación 1 · token_embeddings (Embedding)
   entra: los números
   sale:  un vector por palabra (4 palabras × 4 números)

      Once → [+0.84, -0.36, -1.15, -0.56]
      upon → [+0.03, -0.63, -0.47, +0.38]
         a → [+0.61, +1.32, +1.07, -1.22]
      time → [-0.47, -1.05, +0.43, -1.55]

━━ Estación 2 · bloque 1 (TransformerBlock)
   entra: vectores (4 palabras × 4 números)
   sale:  vectores corregidos, misma forma

   seguimos a «time»:
     entra                         [-0.47, -1.05, +0.43, -1.55]
     a) attention_norm (RMSNorm)   [-0.48, -1.06, +0.43, -1.57]
     b) attention                  [+0.30, +0.30, -0.31, +0.46]   ← la corrección que propone la atención
     c) entra + atención (atajo)   [-0.17, -0.75, +0.11, -1.09]
     d) feed_forward_norm          [-0.25, -1.12, +0.17, -1.63]
     e) feed_forward (SwiGLU)      [-0.22, +0.69, -0.84, -0.67]   ← la corrección que propone SwiGLU
     f) c + SwiGLU (atajo)         [-0.38, -0.07, -0.73, -1.75]   = sale del bloque

━━ Estación 3 · bloque 2 (TransformerBlock)
   entra: vectores (4 palabras × 4 números)
   sale:  vectores corregidos, misma forma

   seguimos a «time»:
     entra                         [-0.38, -0.07, -0.73, -1.75]
     a) attention_norm (RMSNorm)   [-0.40, -0.07, -0.76, -1.81]
     b) attention                  [+0.07, +0.59, -0.11, -0.24]   ← la corrección que propone la atención
     c) entra + atención (atajo)   [-0.31, +0.53, -0.84, -1.99]
     d) feed_forward_norm          [-0.28, +0.47, -0.75, -1.77]
     e) feed_forward (SwiGLU)      [+1.66, -1.30, +1.13, +0.73]   ← la corrección que propone SwiGLU
     f) c + SwiGLU (atajo)         [+1.34, -0.77, +0.29, -1.26]   = sale del bloque

━━ Estación 4 · final_norm (RMSNorm)
   entra: la salida del último bloque
   sale:  los mismos vectores, normalizados

   «time» → [+1.33, -0.77, +0.29, -1.25]

━━ Estación 5 · output_layer (Linear d_model → 10000)
   entra: vectores (4 palabras × 4 números)
   sale:  (1, 4, 10000): una puntuación por palabra posible, en cada posición

   tras «Once»: puntuaciones entre -0.1024 y +0.0962 (las 6 primeras: +0.025, +0.003, +0.016, -0.005, -0.007, +0.007)
   tras «upon»: puntuaciones entre -0.0908 y +0.1064 (las 6 primeras: -0.015, +0.039, +0.007, +0.012, -0.008, -0.011)
   tras «a»: puntuaciones entre -0.0981 y +0.0919 (las 6 primeras: +0.004, -0.049, -0.014, -0.032, +0.037, +0.009)
   tras «time»: puntuaciones entre -0.0995 y +0.0902 (las 6 primeras: -0.006, -0.005, -0.006, +0.009, -0.006, +0.001)

━━ Estación 6 · softmax → probabilidades de la palabra siguiente
   entra: puntuaciones
   sale:  porcentajes que suman 100 %

   tras «Once» → 'ither' 0.0110 %, 'thread' 0.0110 %, '}' 0.0110 % · la de verdad, 'upon': 0.0103 %
   tras «upon» → 'burns' 0.0111 %, '}' 0.0111 %, 'nap' 0.0110 % · la de verdad, 'a': 0.0101 %
   tras «a» → 'Jamie' 0.0110 %, 'powers' 0.0109 %, 'Yesterday' 0.0109 % · la de verdad, 'time': 0.0101 %
   tras «time» → 'appy' 0.0109 %, 'tissue' 0.0109 %, 'jolly' 0.0109 %
   (sin entrenar: todo ronda 1/10.000 = 0,01 %; aprender es subir el % de la palabra de verdad)

━━ Estación 7 · comprobaciones
   entra: el modelo entero
   sale:  dos propiedades y la cuenta de parámetros

   causal: cambio la última palabra por «dog» → ¿las predicciones anteriores son iguales? True
   parámetros: count_parameters = 80.292 · expected_parameter_count = 80.292
     Embedding (tabla de entrada)               40.000
     Atención (4 matrices × 2 bloques)             128
     SwiGLU (3 matrices × 2 bloques)               144
     RMSNorm (todas)                                20
     Capa de salida                             40.000
   modelo real (config por defecto): 3.413.120 parámetros

PRODUCTO: (1, 4) números → (1, 4, 10000) probabilidades de la palabra siguiente
```

**Qué mirar:**
- **Bloque 1, paso c):** `entra + atención` = `[-0.47, -1.05, +0.43, -1.55] + [+0.30, +0.30, -0.31, +0.46]` = `[-0.17, -0.75, +0.11, -1.09]`. Es una suma, número a número: el atajo.
- **Estación 6:** sin entrenar, la palabra de verdad recibe ≈ 0,01 % (por ejemplo, tras «Once» la de verdad, «upon», tiene 0,0103 %). Entrenar será subir ese número.
- **Comprobaciones:** cambiar la última palabra no cambia las predicciones anteriores; y el código y la fórmula cuentan los mismos parámetros.

## A tamaño real (128 números, 4 cabezas, 4 bloques)

```bash
uv run python scripts/fabrica_modelo.py
```

```text
MODELO: d_model=128, 4 cabezas, 4 bloques, d_ff=384, vocabulario 10000
ENTRADA: 'Once upon a time' → [427, 437, 259, 396] ['Once', ' upon', ' a', ' time']   forma (1, 4)

━━ Estación 1 · token_embeddings (Embedding)
   entra: los números
   sale:  un vector por palabra (4 palabras × 128 números)

      Once → [+1.29, +0.99, +0.20, +0.05, …]
      upon → [+0.66, +0.79, -0.58, -0.34, …]
         a → [-1.37, -1.03, +0.31, -0.59, …]
      time → [+1.10, +0.96, +1.27, +2.64, …]

━━ Estación 2 · bloque 1 (TransformerBlock)
   entra: vectores (4 palabras × 128 números)
   sale:  vectores corregidos, misma forma

   seguimos a «time»:
     entra                         [+1.10, +0.96, +1.27, +2.64, …]
     a) attention_norm (RMSNorm)   [+1.09, +0.95, +1.26, +2.61, …]
     b) attention                  [+0.37, -0.18, +0.53, +0.60, …]   ← la corrección que propone la atención
     c) entra + atención (atajo)   [+1.47, +0.78, +1.81, +3.24, …]
     d) feed_forward_norm          [+1.29, +0.68, +1.58, +2.83, …]
     e) feed_forward (SwiGLU)      [-0.25, +0.12, -0.57, -0.06, …]   ← la corrección que propone SwiGLU
     f) c + SwiGLU (atajo)         [+1.22, +0.91, +1.23, +3.18, …]   = sale del bloque

━━ Estación 3 · bloque 2 (TransformerBlock)
   entra: vectores (4 palabras × 128 números)
   sale:  vectores corregidos, misma forma

   seguimos a «time»:
     entra                         [+1.22, +0.91, +1.23, +3.18, …]
     a) attention_norm (RMSNorm)   [+1.03, +0.76, +1.04, +2.68, …]
     b) attention                  [-0.13, +0.86, +0.02, -0.11, …]   ← la corrección que propone la atención
     c) entra + atención (atajo)   [+1.09, +1.77, +1.26, +3.07, …]
     d) feed_forward_norm          [+0.81, +1.32, +0.94, +2.29, …]
     e) feed_forward (SwiGLU)      [-0.36, -0.33, +0.15, -0.18, …]   ← la corrección que propone SwiGLU
     f) c + SwiGLU (atajo)         [+0.73, +1.44, +1.41, +2.89, …]   = sale del bloque

━━ Estación 4 · bloque 3 (TransformerBlock)
   entra: vectores (4 palabras × 128 números)
   sale:  vectores corregidos, misma forma

   seguimos a «time»:
     entra                         [+0.73, +1.44, +1.41, +2.89, …]
     a) attention_norm (RMSNorm)   [+0.53, +1.05, +1.03, +2.10, …]
     b) attention                  [+0.07, +0.09, -0.81, +0.70, …]   ← la corrección que propone la atención
     c) entra + atención (atajo)   [+0.80, +1.53, +0.60, +3.59, …]
     d) feed_forward_norm          [+0.51, +0.97, +0.38, +2.27, …]
     e) feed_forward (SwiGLU)      [+0.39, -0.04, +0.47, +0.39, …]   ← la corrección que propone SwiGLU
     f) c + SwiGLU (atajo)         [+1.19, +1.49, +1.07, +3.98, …]   = sale del bloque

━━ Estación 5 · bloque 4 (TransformerBlock)
   entra: vectores (4 palabras × 128 números)
   sale:  vectores corregidos, misma forma

   seguimos a «time»:
     entra                         [+1.19, +1.49, +1.07, +3.98, …]
     a) attention_norm (RMSNorm)   [+0.76, +0.95, +0.68, +2.54, …]
     b) attention                  [+0.14, +0.21, +1.40, -0.11, …]   ← la corrección que propone la atención
     c) entra + atención (atajo)   [+1.34, +1.70, +2.47, +3.87, …]
     d) feed_forward_norm          [+0.73, +0.92, +1.34, +2.10, …]
     e) feed_forward (SwiGLU)      [-0.50, -0.42, +0.47, +0.65, …]   ← la corrección que propone SwiGLU
     f) c + SwiGLU (atajo)         [+0.84, +1.28, +2.94, +4.52, …]   = sale del bloque

━━ Estación 6 · final_norm (RMSNorm)
   entra: la salida del último bloque
   sale:  los mismos vectores, normalizados

   «time» → [+0.44, +0.68, +1.56, +2.39, …]

━━ Estación 7 · output_layer (Linear d_model → 10000)
   entra: vectores (4 palabras × 128 números)
   sale:  (1, 4, 10000): una puntuación por palabra posible, en cada posición

   tras «Once»: puntuaciones entre -0.6161 y +0.7386 (las 6 primeras: -0.069, -0.197, -0.183, +0.081, -0.033, +0.023)
   tras «upon»: puntuaciones entre -0.5046 y +0.5858 (las 6 primeras: -0.124, -0.119, -0.270, +0.267, -0.040, +0.228)
   tras «a»: puntuaciones entre -0.6309 y +0.5653 (las 6 primeras: -0.070, -0.128, -0.385, +0.420, -0.006, +0.150)
   tras «time»: puntuaciones entre -0.6325 y +0.6713 (las 6 primeras: -0.128, +0.022, +0.071, +0.286, +0.115, +0.057)

━━ Estación 8 · softmax → probabilidades de la palabra siguiente
   entra: puntuaciones
   sale:  porcentajes que suman 100 %

   tras «Once» → 'nies' 0.0207 %, 'Ċ' 0.0187 %, 'Izzy' 0.0180 % · la de verdad, 'upon': 0.0085 %
   tras «upon» → 'nies' 0.0178 %, 'tidied' 0.0171 %, 'forests' 0.0166 % · la de verdad, 'a': 0.0080 %
   tras «a» → 'rained' 0.0174 %, 'kelly' 0.0167 %, 'Those' 0.0167 % · la de verdad, 'time': 0.0110 %
   tras «time» → 'limes' 0.0193 %, 'wid' 0.0176 %, 'smallest' 0.0172 %
   (sin entrenar: todo ronda 1/10.000 = 0,01 %; aprender es subir el % de la palabra de verdad)

━━ Estación 9 · comprobaciones
   entra: el modelo entero
   sale:  dos propiedades y la cuenta de parámetros

   causal: cambio la última palabra por «dog» → ¿las predicciones anteriores son iguales? True
   parámetros: count_parameters = 3.413.120 · expected_parameter_count = 3.413.120
     Embedding (tabla de entrada)            1.280.000
     Atención (4 matrices × 4 bloques)         262.144
     SwiGLU (3 matrices × 4 bloques)           589.824
     RMSNorm (todas)                             1.152
     Capa de salida                          1.280.000
   modelo real (config por defecto): 3.413.120 parámetros

PRODUCTO: (1, 4) números → (1, 4, 10000) probabilidades de la palabra siguiente
```

**Dónde están los 3.413.120 parámetros:** el 75 % (2.560.000) son las dos tablas de palabras, Embedding y capa de salida. Los 4 bloques suman 852.992.

---

# Parte 2 — El código

## `TransformerBlock.forward` · [L56](../../src/llm/model/transformer.py#L56)

```python
    def forward(self, inputs):
        after_attention = inputs + self.attention(self.attention_norm(inputs))
        return after_attention + self.feed_forward(self.feed_forward_norm(after_attention))
```

Dos líneas, dos mitades. Léelas de dentro hacia fuera:
1. `self.attention_norm(inputs)`: una copia normalizada.
2. `self.attention(...)`: la atención propone una corrección.
3. `inputs + ...`: **el atajo**. Se suma al vector original, no a la copia.
4. Lo mismo con SwiGLU sobre el resultado.

**¿Por qué sumar y no reemplazar?** Si cada pieza reemplazara el vector, con muchos bloques la
información del principio se iría deformando hasta perderse, y al entrenar las señales de corrección
llegarían muy debilitadas a los primeros bloques. Con la suma, el vector original **siempre pasa
entero** y cada pieza solo añade lo que aporta.

## `TransformerLM.__init__` · [L69](../../src/llm/model/transformer.py#L69)

```python
        self.token_embeddings = Embedding(config.vocab_size, config.d_model)
        shared_rope = RotaryPositionalEmbedding(config.rope_theta, config.d_model // config.num_heads, config.context_length)
        self.layers = nn.ModuleList(TransformerBlock(config, shared_rope) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.d_model)
        self.output_layer = Linear(config.d_model, config.vocab_size)
```

- **`nn.ModuleList`**: una lista de bloques que PyTorch reconoce como parte del modelo, así sus
  pesos se cuentan y se entrenan. Con una lista normal de Python, los bloques serían invisibles para
  el optimizador.
- **`shared_rope`**: una sola tabla de giros para todos los bloques, porque los ángulos son iguales.
- Antes de todo, `check_heads_divide_model` comprueba que 128 se puede repartir entre las cabezas.

## `TransformerLM.forward` · [L81](../../src/llm/model/transformer.py#L81)

```python
        if sequence_length > self.context_length:
            raise ValueError(...)
        hidden = self.token_embeddings(token_ids)          # (lote, posiciones, d_model)
        for block in self.layers:
            hidden = block(hidden)                          # misma forma en cada bloque
        return self.output_layer(self.final_norm(hidden))   # (lote, posiciones, vocab_size)
```

Se lee como el dibujo del modelo: Embedding → bloques uno tras otro → norma final → capa de salida.
Devuelve **puntuaciones**, no porcentajes: el softmax se aplicará al medir el error (PR 5) y al
generar texto (PR 7).

## `count_parameters` y `expected_parameter_count` · [L93](../../src/llm/model/transformer.py#L93)

```python
def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())
```

`model.parameters()` recorre todos los pesos aprendibles del modelo y `numel()` dice cuántos números
tiene cada uno. Los ángulos de RoPE **no** cuentan: son buffers, no se aprenden. La fórmula hace la
misma cuenta a mano (`2·V·d + capas·(4·d² + 3·d·d_ff + 2·d) + d`), y un test comprueba que coinciden.
