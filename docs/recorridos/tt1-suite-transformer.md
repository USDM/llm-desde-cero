# Recorrido — TK-transformer-1: las promesas del Transformer, escritas como tests

> PR #18 · Issue #11 · Especificación: [`specs/FEAT-transformer/02b-module-v1.md`](../../specs/FEAT-transformer/02b-module-v1.md)

**La idea en una imagen.** Igual que con el tokenizador: antes de construir, escribimos la
**lista del inspector**. Aquí son 30 promesas, repartidas entre los 6 PRs que vienen. También
dejamos montado el **esqueleto**: los ficheros y las funciones con su nombre, su descripción y la
**forma de los tensores** que reciben y devuelven, pero vacías.

Y hay una novedad: un **vigilante** que, desde hoy, comprueba que en el modelo no se cuele ninguna
pieza hecha de PyTorch. Prometimos escribirlo todo nosotros, y él se asegura de que se cumpla.

---

# Parte 1 — La fábrica

## El mapa: qué crea este PR

| Bloque | Función | Dónde | ¿Funciona ya? |
|---|---|---|---|
| **A · Vigilante** | `dotted_name` | `tests/test_sin_atajos.py` | ✓ |
| | `find_shortcuts` | `tests/test_sin_atajos.py` | ✓ |
| **B · Marcas** | `pendiente`, `pendiente_comando` | `tests/conftest.py` | ✓ |
| | `tiny_model_config` | `tests/conftest.py` | ✓ |
| **C · Promesas** | 30 tests en `tests/test_t2_…` a `test_t7_…` | `tests/` | pendientes (xfail) |
| **Esqueleto** | `Linear`, `Embedding`, `RMSNorm`, `softmax`, `silu`, `SwiGLU` | `model/layers.py` | TK-2 |
| | `RotaryPositionalEmbedding`, `scaled_dot_product_attention`, `MultiHeadSelfAttention` | `model/attention.py` | TK-3 |
| | `ModelConfig`, `TransformerBlock`, `TransformerLM`, `count_parameters`, `expected_parameter_count` | `model/transformer.py` | TK-4 |
| | `cross_entropy` · `AdamW`, `cosine_learning_rate`, `clip_gradient_norm` | `training/loss.py` · `training/optimizer.py` | TK-5 |
| | `prepare_token_files`, `load_tokens`, `get_batch` · `save_checkpoint`, `load_checkpoint` · `TrainingSettings`, `train_one_step` · comandos `llm.data`, `llm.train` | `training/` · `llm/` | TK-6 |
| | `generate` · comando `llm.generate` | `model/generation.py` · `llm/` | TK-7 |

Las funciones del esqueleto todavía no transforman nada: solo lanzan «pendiente». Por eso la
fábrica de este PR pasa por lo que **sí** funciona (bloques A y B) y genera el mapa de promesas
(bloque C) **leyéndolo de los propios tests**, para que no pueda desviarse de ellos.

## La salida real

```bash
uv run python scripts/fabrica_suite_transformer.py
```

```text
══ A. EL VIGILANTE DE ATAJOS ══

━━ Estación A1 · ast.parse
   entra: un fichero con trampas
   sale:  su árbol de sintaxis (el código, ya sin comentarios)

    1 │ import torch.nn.functional as F
    2 │ from torch import nn
    3 │ 
    4 │ class Capa(nn.Module):
    5 │     def __init__(self):
    6 │         super().__init__()
    7 │         self.proyeccion = nn.Linear(4, 4)      # atajo: la Linear de PyTorch
    8 │     def forward(self, x):
    9 │         # nn.Linear en un comentario no cuenta
   10 │         return x.softmax(dim=-1)               # atajo: el softmax de PyTorch

━━ Estación A2 · dotted_name
   entra: cada nodo «algo.algo» del árbol
   sale:  su nombre con puntos

   línea 4: nn.Module
   línea 7: self.proyeccion
   línea 7: nn.Linear
   línea 10: x.softmax

━━ Estación A3 · find_shortcuts
   entra: el fichero
   sale:  la lista de atajos encontrados

   ✗ trampa.py:1 importa ['torch.nn.functional']
   ✗ trampa.py:7 usa nn.Linear
   ✗ trampa.py:10 llama a .softmax()
   (el comentario de la línea 9 no aparece: el árbol de sintaxis no tiene comentarios)

━━ Estación A4 · find_shortcuts sobre el código real
   entra: src/llm/model y src/llm/training
   sale:  ningún atajo

   ✓ model/__init__.py
   ✓ model/attention.py
   ✓ model/generation.py
   ✓ model/layers.py
   ✓ model/transformer.py
   ✓ training/__init__.py
   ✓ training/checkpoint.py
   ✓ training/data.py
   ✓ training/loop.py
   ✓ training/loss.py
   ✓ training/optimizer.py

══ B. LAS MARCAS DE «PENDIENTE» ══

━━ Estación B1 · pendiente(n) / pendiente_comando(n)
   entra: un número de ticket
   sale:  una marca xfail estricta

   xfail(strict=True, raises=NotImplementedError, reason='Se implementa en TK-transformer-2')
   xfail(strict=True, raises=—, reason='Se implementa en TK-transformer-6')
   pendiente: solo cuenta como «esperado» el NotImplementedError del esqueleto.
   pendiente_comando: para comandos en otro proceso, donde ese error no llega al test.

━━ Estación B2 · tiny_model_config
   entra: nada
   sale:  la configuración minúscula de los tests

   ModelConfig(vocab_size=300, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64, rope_theta=10000.0)

══ C. EL MAPA DE PROMESAS (leído de los tests) ══

━━ Estación C1 · ast sobre tests/test_t*.py
   entra: los ficheros de test
   sale:  cada promesa con su ticket

   TK-2 · test_linear_igual_que_la_oficial
   TK-2 · test_linear_se_inicializa_como_cs336
          D-init: normal truncada, std = sqrt(2/(entrada+salida)), recortada a ±3 std.
   TK-2 · test_embedding_igual_que_la_oficial
   TK-2 · test_rmsnorm_igual_que_la_oficial
   TK-2 · test_rmsnorm_calcula_en_float32_y_devuelve_el_tipo_de_entrada
   TK-2 · test_softmax_igual_que_la_oficial_incluso_con_numeros_enormes
   TK-2 · test_swiglu_igual_que_la_composicion_oficial
   TK-3 · test_rope_igual_que_la_referencia_con_complejos
   TK-3 · test_rope_conserva_la_longitud_de_los_vectores
   TK-3 · test_rope_hace_que_q_por_k_dependa_solo_de_la_distancia
   TK-3 · test_atencion_igual_que_la_oficial_con_mascara_causal
   TK-3 · test_multihead_igual_que_montarla_con_piezas_oficiales
          Sin RoPE, nuestra atención multi-cabeza = proyectar, partir en cabezas, atención oficial y juntar.
   TK-4 · test_forma_de_la_salida
   TK-4 · test_numero_de_parametros_coincide_con_la_formula
   TK-4 · test_no_mira_el_futuro
          AC-causal: cambiar el último token no cambia las predicciones de las posiciones anteriores.
   TK-4 · test_secuencia_mas_larga_que_el_contexto_da_error
   TK-4 · test_cabezas_que_no_dividen_d_model_dan_error
   TK-5 · test_perdida_igual_que_la_oficial_incluso_con_numeros_enormes
   TK-5 · test_adamw_deja_los_mismos_pesos_que_el_de_pytorch
   TK-5 · test_programa_de_learning_rate_calculado_a_mano
   TK-5 · test_recorte_de_gradiente_igual_que_el_de_pytorch
   TK-5 · test_un_modelo_minusculo_memoriza_un_lote
          AC-sobreajuste: si todo encaja, el modelo puede aprenderse de memoria unos pocos ejemplos.
   TK-6 · test_prepare_parte_por_cuentos_y_guarda_uint16
   TK-6 · test_get_batch_da_objetivos_desplazados_una_posicion
   TK-6 · test_retomar_da_exactamente_lo_mismo_que_no_parar
          AC-retomar: 10 pasos seguidos = 5 + guardar + cargar + 5.
   TK-6 · test_datos_inexistentes_dan_error_claro
          ERR-datos.
   TK-7 · test_temperatura_cero_elige_siempre_el_mas_probable
   TK-7 · test_para_al_generar_fin_de_texto
   TK-7 · test_usa_solo_los_ultimos_tokens_que_caben_en_el_contexto
   TK-7 · test_misma_semilla_mismo_texto
```

## Qué mirar

| Estación | Lo interesante |
|---|---|
| **A1** | Python puede leer su propio código como un **árbol** (`ast`). En el árbol no hay comentarios: por eso un `nn.Linear` escrito en un comentario no cuenta como trampa. |
| **A2** | `dotted_name` reconstruye nombres como `nn.Linear` o `x.softmax` a partir del árbol. |
| **A3** | Encuentra las tres trampas del ejemplo: importar `torch.nn.functional`, usar `nn.Linear` y llamar a `.softmax()`. |
| **A4** | Nuestro esqueleto real está limpio. A partir de hoy, si un PR mete un atajo, este test se pone en rojo. |
| **B1** | Las dos clases de «pendiente». La normal solo acepta el error «aún no implementado». La de comandos acepta cualquier fallo, porque el comando corre en otro proceso. |
| **C1** | Las 30 promesas, cada una con el ticket que la cumplirá. Es la lista que iremos tachando. |

---

# Parte 2 — El código explicado

## El vigilante · [`tests/test_sin_atajos.py`](../../tests/test_sin_atajos.py)

```python
FORBIDDEN_NAMES = {"nn.Linear", "nn.Embedding", "nn.RMSNorm", …, "scaled_dot_product_attention", "cross_entropy"}
FORBIDDEN_MODULES = ("torch.nn.functional", "torch.optim")
FORBIDDEN_METHODS = {"softmax", "log_softmax", "sigmoid"}
```

Tres listas negras:
- **Nombres:** las piezas que prometimos escribir nosotros.
- **Módulos enteros:** no se puede ni importar `torch.nn.functional` (donde viven las funciones
  hechas) ni `torch.optim` (donde viven los optimizadores hechos).
- **Métodos:** `tensor.softmax()` es otra forma de usar el softmax de PyTorch.

```python
def find_shortcuts(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    own_function_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):   # ¿importa algo prohibido?
            ...
        if isinstance(node, ast.Attribute):                  # ¿usa nn.Linear, cross_entropy…?
            ...
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):   # ¿llama a .softmax()?
            if node.func.attr in FORBIDDEN_METHODS and node.func.attr not in own_function_names:
                ...
```

1. `ast.parse` convierte el fichero en un árbol (sin comentarios ni espacios).
2. `ast.walk` recorre todos sus nodos.
3. Por cada tipo de nodo (importación, nombre con punto o llamada) mira si está en la lista negra.
4. `own_function_names` evita un falso positivo: nuestro propio `softmax` sí está permitido.

El test `test_el_detector_encuentra_atajos` **vigila al vigilante**: si un día dejara de detectar
trampas, ese test fallaría.

## Las marcas · [`tests/conftest.py`](../../tests/conftest.py)

```python
def pendiente(ticket):
    return pytest.mark.xfail(strict=True, raises=NotImplementedError, reason=f"Se implementa en TK-transformer-{ticket}")
```

Igual que en el tokenizador, pero ahora con el **número de ticket**: cada promesa dice en qué
PR se cumplirá. En ese PR se borra la marca y el test tiene que pasar a verde.

## Cómo comprueban las promesas los tests

Hay cinco tipos de comprobación. Merece la pena entenderlos, porque son los que verás pasar a
verde PR a PR.

**1. «Igual que la oficial»** (`test_t2_capas.py`, `test_t3_atencion.py`, `test_t5_optimizacion.py`)

```python
layer = Linear(8, 5)
assert torch.allclose(layer(inputs), F.linear(inputs, layer.weight), atol=1e-5)
```

Le damos **los mismos pesos** a nuestra pieza y a la de PyTorch, y deben dar el mismo resultado
(con una tolerancia de 1e-5 por los redondeos). Aquí, en los tests, sí podemos usar
`F.linear`: es la **hoja de respuestas**, como tiktoken en la fase 1.

**2. «Una referencia independiente»** (RoPE)

PyTorch no trae RoPE, así que el test la calcula de **otra forma**: cada pareja de números se ve
como un número complejo y se gira multiplicándolo por e^(i·ángulo). Si nuestra versión y esta
coinciden, las dos están bien.

**3. «Una propiedad que tiene que cumplirse»**

```python
def test_no_mira_el_futuro():
    changed[0, -1] = (changed[0, -1] + 1) % config.vocab_size      # cambio solo la última palabra
    assert torch.allclose(model(token_ids)[:, :-1], model(changed)[:, :-1])   # lo anterior no cambia
```

No comparamos con nadie: comprobamos una regla. Si el modelo «mirara el futuro», cambiar la
última palabra alteraría las predicciones anteriores.

**4. «Aprende»** (`test_un_modelo_minusculo_memoriza_un_lote`)

Un modelo minúsculo, un solo lote de 4 ejemplos y 300 pasos de entrenamiento: la pérdida tiene
que bajar de 0,5. Si algo está mal conectado (los gradientes, el optimizador, la máscara), no lo
conseguirá. Es la prueba más completa: depende de todas las piezas a la vez.

**5. «Parar no cambia nada»** (`test_retomar_da_exactamente_lo_mismo_que_no_parar`)

Entrenamos 10 pasos seguidos. Por otro lado, 5 pasos, guardamos, cargamos en un modelo nuevo y
damos 5 más. Los pesos tienen que ser **idénticos**, no parecidos (`torch.equal`). Para eso el
checkpoint tiene que guardarlo todo: pesos, optimizador y el estado del azar que elige los lotes.

## Comprobaciones previas

Antes de dejar estas promesas fijas, comprobé a mano los números que llevan escritos, porque un
test mal escrito quedaría escondido detrás de su marca hasta que llegara su ticket:

- Parámetros del modelo por defecto: 2·10.000·128 + 4·(4·128² + 3·128·384 + 2·128) + 128 = **3.413.120**.
- Learning rate a mitad del coseno: 0,1 + ½·(1 + cos(π/2))·0,9 = **0,55**.
- La referencia de RoPE con complejos cumple la propiedad de distancia (diferencia 0,0).
