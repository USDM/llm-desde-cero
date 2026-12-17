# Recorrido — TK-tokenizador-bpe-3: texto → números → texto

> Código: [`tokenizer.py`](../../src/llm/tokenizer/tokenizer.py) · [`gpt2_format.py`](../../src/llm/tokenizer/gpt2_format.py) · [`__main__.py`](../../src/llm/tokenizer/__main__.py) · PR #8
> Fichas: [Tokenizar texto](../sistema/casos-de-uso/tokenizar-texto.md) · [Formato del tokenizador](../sistema/infraestructura/formato-tokenizador.md)

**La idea en una imagen.** En el PR 2 *inventamos* las abreviaturas: el diccionario. Este PR
hace todo lo necesario para **usarlo**: guardarlo en el disco, volver a cargarlo, aplicarlo a
una frase nueva para obtener números, volver de números a texto, y hacerlo todo desde la terminal.

---

# Parte 1 — La fábrica completa

## El mapa: las 18 funciones del PR y dónde aparece cada una

| Bloque | Estación | Función (fichero) | Qué hace |
|---|---|---|---|
| **A · Entrenar y guardar** | A1 | `main` (`__main__.py`) | Lee lo que escribiste en la terminal y llama al comando correspondiente |
| | A1 | `build_argument_parser` (`__main__.py`) | Define los comandos `train`, `encode` y `decode` y sus opciones |
| | A1 | `run_train` (`__main__.py`) | El comando `train`: entrena, mide el tiempo y guarda |
| | A1 | `print_training_progress` (`__main__.py`) | Imprime «fusiones: 1000/9743…» |
| | A1 | `train_bpe(…, on_progress)` (`bpe.py`, **cambio**) | El entrenamiento del PR 2, ahora avisa tras cada fusión |
| **B · Qué queda en el disco** | B1 | `build_gpt2_byte_to_character` (`gpt2_format.py`) | Da a cada uno de los 256 bytes un carácter visible |
| | B2 | `Tokenizer.save` (`tokenizer.py`) | Guarda el tokenizador en una carpeta |
| | B2 | `save_vocab_and_merges` (`gpt2_format.py`) | Escribe `vocab.json` y `merges.txt` |
| | B2 | `piece_to_visible_text` (`gpt2_format.py`) | `b" the"` → `"Ġthe"` |
| **C · Cargar** | C1 | `Tokenizer.from_dir` (`tokenizer.py`) | Carga un tokenizador desde una carpeta |
| | C1 | `load_vocab_and_merges` (`gpt2_format.py`) | Lee `vocab.json` y `merges.txt` |
| | C1 | `visible_text_to_piece` (`gpt2_format.py`) | `"Ġthe"` → `b" the"` |
| | C2 | `Tokenizer.__init__` (`tokenizer.py`) | Prepara tres tablas de consulta |
| **D · Codificar** | D1–D4 | `encode` (`tokenizer.py`) | Frase → números |
| | D3–D4 | `encode_pretoken` (`tokenizer.py`) | Una palabra → sus números, con memoria |
| | D3 | `apply_merges` (`tokenizer.py`) | Aplica las abreviaturas a una palabra |
| **E · Decodificar** | E1 | `decode` (`tokenizer.py`) | Números → frase |
| **F · Terminal** | F1 | `run_encode` (`__main__.py`) | El comando `encode` |
| | F2 | `run_decode` (`__main__.py`) | El comando `decode` |
| | F3 | `main` (de nuevo) | Convierte los errores en un mensaje claro |

Del PR 2 se **reutilizan** `split_on_special_tokens`, `pretokenize`, `split_into_bytes`,
`adjacent_pairs` y `merge_pair_in_word` (estaciones D1–D3).

## La salida real

Puedes ejecutarla tú (tarda unos 20 s porque entrena de verdad):

```bash
uv run python scripts/fabrica_tokenizer.py
uv run python scripts/fabrica_tokenizer.py "tu propia frase"
```

`Ġ` es el espacio, como en `vocab.json`. `#N` es el **rango** de una fusión: la N-ésima que se aprendió.

```text
══════════════════════════════════════════════════════════════════════════════
 A. ENTRENAR Y GUARDAR (comando train)
══════════════════════════════════════════════════════════════════════════════

━━ Estación A1 · main → run_train → train_bpe(on_progress=print_training_progress) → Tokenizer(...).save
   entra: data/TinyStoriesV2-GPT4-valid.txt (22 MB de cuentos)
   sale:  carpeta tinystories-10k/ con vocab.json y merges.txt

   $ python -m llm.tokenizer train --input data/TinyStoriesV2-GPT4-valid.txt --vocab-size 10000 --out …/tinystories-10k
     fusiones: 1000/9743
     fusiones: 2000/9743
     fusiones: 3000/9743
     fusiones: 4000/9743
     fusiones: 5000/9743
     fusiones: 6000/9743
     fusiones: 7000/9743
     fusiones: 8000/9743
     fusiones: 9000/9743
     fusiones: 9743/9743
   Vocabulario de 10000 piezas guardado en …/tinystories-10k (20.1 s)

   · main lee los argumentos y llama a run_train.
   · run_train llama a train_bpe (PR #7) pasándole print_training_progress como on_progress:
     el entrenamiento la llama tras cada fusión y ella solo imprime cada 1000.
   · Al terminar, run_train crea un Tokenizer con el resultado y llama a .save().

══════════════════════════════════════════════════════════════════════════════
 B. QUÉ QUEDÓ EN EL DISCO (formato GPT-2)
══════════════════════════════════════════════════════════════════════════════

━━ Estación B1 · build_gpt2_byte_to_character → BYTE_TO_CHARACTER
   entra: los 256 bytes
   sale:  un carácter visible para cada uno

   byte 116 b't'     → 't'
   byte 104 b'h'     → 'h'
   byte 101 b'e'     → 'e'
   byte  32 b' '     → 'Ġ'
   byte  10 b'\n'    → 'Ċ'
   byte 195 b'\xc3'  → 'Ã'
   byte 177 b'\xb1'  → '±'
   (los visibles se quedan igual; el espacio se disfraza de «Ġ», el salto de línea de «Ċ»;
    195 y 177 son los dos bytes de «ñ»)

━━ Estación B2 · Tokenizer.save → save_vocab_and_merges → piece_to_visible_text
   entra: vocabulario (id → bytes) y fusiones (pares de bytes)
   sale:  dos ficheros de texto

   piece_to_visible_text(b' the'  ) → 'Ġthe'
   piece_to_visible_text(b'Lily'  ) → 'Lily'
   piece_to_visible_text(b'\n'    ) → 'Ċ'

   vocab.json (algunas entradas):
     't'             : 116
     '<|endoftext|>' : 256
     'Ġt'            : 257
     'he'            : 258
     'Ġthe'          : 262
     'Lily'          : 671

   merges.txt (primeras líneas; el orden de las líneas es el rango):
     '#version: 0.2' 
     'Ġ t'             ← rango #0
     'h e'             ← rango #1
     'Ġ a'             ← rango #2
     'Ġ s'             ← rango #3

══════════════════════════════════════════════════════════════════════════════
 C. CARGAR (from_dir)
══════════════════════════════════════════════════════════════════════════════

━━ Estación C1 · Tokenizer.from_dir → load_vocab_and_merges → visible_text_to_piece
   entra: la carpeta
   sale:  vocabulario y fusiones otra vez como bytes

   visible_text_to_piece('Ġthe' ) → b' the'
   visible_text_to_piece('Lily' ) → b'Lily'
   visible_text_to_piece('Ċ'    ) → b'\n'
   cargado: 10000 piezas, 9743 fusiones

━━ Estación C2 · Tokenizer.__init__
   entra: vocabulario + fusiones
   sale:  tres tablas de consulta rápida

   id_by_piece       (pieza → id):   'Ġthe' → 262
   merge_rank        (fusión → rango): Ġ+t → #0, h+e → #1, Ġ+a → #2, …
   ids_by_pretoken   (memoria de palabras): {} (vacía al empezar)

══════════════════════════════════════════════════════════════════════════════
 D. CODIFICAR UNA FRASE (encode)
══════════════════════════════════════════════════════════════════════════════
   ENTRADA: 'The cat sat. The cat ran.<|endoftext|>Lily smiled!'

━━ Estación D1 · encode → split_on_special_tokens (PR #7)
   entra: la frase
   sale:  trozos; las marcas aparte

   'The cat sat. The cat ran.'
   '<|endoftext|>'              → es una marca: encode la cambia directamente por 256
   'Lily smiled!'

━━ Estación D2 · encode → pretokenize (PR #7)
   entra: cada trozo normal
   sale:  palabras

   'The cat sat. The cat ran.'  → ['The', 'Ġcat', 'Ġsat', '.', 'ĠThe', 'Ġcat', 'Ġran', '.']
   'Lily smiled!'               → ['Lily', 'Ġsmiled', '!']

━━ Estación D3 · encode_pretoken → split_into_bytes (PR #7) → apply_merges
   entra: una palabra
   sale:  sus piezas finales (y se guarda en la memoria)

   «The»  split_into_bytes → T h e
      apply_merges: candidatas [h+e#1, T+h#387] → aplica #1 → T he
      apply_merges: candidatas [T+he#158] → aplica #158 → The

   «Ġcat»  split_into_bytes → Ġ c a t
      apply_merges: candidatas [Ġ+c#21, a+t#40] → aplica #21 → Ġc a t
      apply_merges: candidatas [a+t#40, Ġc+a#782] → aplica #40 → Ġc at
      apply_merges: candidatas [Ġc+at#196] → aplica #196 → Ġcat

   «Ġsat»  split_into_bytes → Ġ s a t
      apply_merges: candidatas [Ġ+s#3, a+t#40, s+a#7362] → aplica #3 → Ġs a t
      apply_merges: candidatas [Ġs+a#35, a+t#40] → aplica #35 → Ġsa t
      apply_merges: candidatas [Ġsa+t#835] → aplica #835 → Ġsat

   «.»  split_into_bytes → .

   «ĠThe»  split_into_bytes → Ġ T h e
      apply_merges: candidatas [h+e#1, Ġ+T#13, T+h#387] → aplica #1 → Ġ T he
      apply_merges: candidatas [Ġ+T#13, T+he#158] → aplica #13 → ĠT he
      apply_merges: candidatas [ĠT+he#27] → aplica #27 → ĠThe

   «Ġcat»  ya está en ids_by_pretoken → se reutiliza sin recalcular

   «Ġran»  split_into_bytes → Ġ r a n
      apply_merges: candidatas [a+n#45, Ġ+r#78, r+a#193] → aplica #45 → Ġ r an
      apply_merges: candidatas [Ġ+r#78] → aplica #78 → Ġr an
      apply_merges: candidatas [Ġr+an#339] → aplica #339 → Ġran

   «.»  ya está en ids_by_pretoken → se reutiliza sin recalcular

   «Lily»  split_into_bytes → L i l y
      apply_merges: candidatas [i+l#58, l+y#203] → aplica #58 → L il y
      apply_merges: candidatas [il+y#105] → aplica #105 → L ily
      apply_merges: candidatas [L+ily#414] → aplica #414 → Lily

   «Ġsmiled»  split_into_bytes → Ġ s m i l e d
      apply_merges: candidatas [Ġ+s#3, e+d#7, l+e#46, i+l#58, s+m#6722] → aplica #3 → Ġs m i l e d
      apply_merges: candidatas [e+d#7, l+e#46, i+l#58, Ġs+m#147] → aplica #7 → Ġs m i l ed
      apply_merges: candidatas [i+l#58, Ġs+m#147, l+ed#888] → aplica #58 → Ġs m il ed
      apply_merges: candidatas [Ġs+m#147, il+ed#297] → aplica #147 → Ġsm il ed
      apply_merges: candidatas [il+ed#297] → aplica #297 → Ġsm iled
      apply_merges: candidatas [Ġsm+iled#307] → aplica #307 → Ġsmiled

   «!»  split_into_bytes → !

   (apply_merges usa adjacent_pairs y merge_pair_in_word del PR #7;
    elige siempre la candidata de rango más bajo = la que se aprendió antes)

━━ Estación D4 · encode_pretoken → id_by_piece
   entra: piezas finales
   sale:  números

   The              → 415
   Ġcat             → 453
   Ġsat             → 1092
   .                → 46
   ĠThe             → 284
   Ġcat             → 453
   Ġran             → 596
   .                → 46
   <|endoftext|>    → 256
   Lily             → 671
   Ġsmiled          → 564
   !                → 33

   memoria tras encode: 9 palabras distintas guardadas (['!', '.', 'Lily', 'The', 'ĠThe', 'Ġcat', 'Ġran', 'Ġsat', 'Ġsmiled'])

   PRODUCTO de encode: [415, 453, 1092, 46, 284, 453, 596, 46, 256, 671, 564, 33]

══════════════════════════════════════════════════════════════════════════════
 E. DECODIFICAR (decode)
══════════════════════════════════════════════════════════════════════════════

━━ Estación E1 · decode
   entra: los números
   sale:  la frase

   1. ¿todos existen en el vocabulario? sí
   2. cada número → sus bytes: [b'The', b' cat', b' sat', b'.', b' The', b' cat', b' ran', b'.', b'<|endoftext|>', b'Lily', b' smiled', b'!']
   3. pegarlos:               b'The cat sat. The cat ran.<|endoftext|>Lily smiled!'
   4. leerlos como UTF-8:     'The cat sat. The cat ran.<|endoftext|>Lily smiled!'
   ¿idéntico a la entrada? sí

   Casos raros: decode([195]) → '�' (medio carácter: «�» en vez de fallar)
                decode([999999]) → ValueError: Ids que no están en el vocabulario: [999999]

══════════════════════════════════════════════════════════════════════════════
 F. LO MISMO DESDE LA TERMINAL
══════════════════════════════════════════════════════════════════════════════

━━ Estación F1 · main → build_argument_parser → run_encode
   entra: una frase
   sale:  números y piezas

   $ python -m llm.tokenizer encode --tokenizer …/tinystories-10k 'The cat sat. The cat ran.<|endoftext|>Lily smiled!'
   415 453 1092 46 284 453 596 46 256 671 564 33
   The | Ġcat | Ġsat | . | ĠThe | Ġcat | Ġran | . | <|endoftext|> | Lily | Ġsmiled | !

━━ Estación F2 · main → build_argument_parser → run_decode
   entra: números
   sale:  la frase

   $ python -m llm.tokenizer decode --tokenizer …/tinystories-10k 415 453 1092 46 284 453 596 46 256 671 564 33
   The cat sat. The cat ran.<|endoftext|>Lily smiled!

━━ Estación F3 · main (captura de errores)
   entra: un fichero que no existe
   sale:  mensaje claro y código 1

   $ python -m llm.tokenizer train --input no-existe.txt …
   error: No existe el fichero de entrada: no-existe.txt   (código de salida: 1)
```

## Qué mirar en cada bloque

| Bloque | Lo interesante |
|---|---|
| **A** | `main → run_train → train_bpe`. La única novedad dentro del entrenamiento es `on_progress`: `train_bpe` llama a `print_training_progress` tras **cada** fusión, y esta solo imprime cada 1000. |
| **B** | El problema de guardar bytes en un fichero de texto. El espacio (byte 32) se escribe `Ġ` y el salto de línea `Ċ`. Los dos bytes de la `ñ` se ven como `Ã±`. En `merges.txt`, **la posición de cada línea es su rango**. |
| **C** | Cargar es la traducción inversa (`Ġthe` → `b" the"`). Después, `__init__` prepara tres tablas: pieza → número, fusión → rango, y una **memoria vacía** de palabras ya codificadas. |
| **D** | **El corazón.** De las parejas que hay en la palabra y figuran en la lista, se aplica **la más antigua**, no la más frecuente. Mira `«The»`: están `h+e` (#1) y `T+h` (#387); gana `h+e` aunque `T` vaya primero. Fíjate también en la **memoria**: la segunda vez que aparecen `Ġcat` y `.` no se recalculan. |
| **D4** | `The` (415) y `ĠThe` (284) son **números distintos**: con espacio delante o sin él, para el modelo son palabras diferentes. Además, el número de una fusión es 257 + su rango: `Ġcat` = 257 + 196 = 453. |
| **E** | Volver es fácil: cada número se cambia por sus bytes y se pegan. Un número que es medio carácter da `�`, y un número que no existe da un error que lo nombra. |
| **F** | Lo mismo desde la terminal. `main` convierte los errores esperables en `error: …` con código 1, sin la traza de Python. |

**Producto:** `[415, 453, 1092, 46, 284, 453, 596, 46, 256, 671, 564, 33]`, 12 números para
51 caracteres, y de vuelta la misma frase.

---

# Lo que el tokenizador guarda por dentro

El tokenizador es un **traductor con un diccionario**: recibe lo que salió del entrenamiento
y, antes de trabajar, se prepara **fichas de consulta rápida**. Todo ocurre en `__init__`:

```python
def __init__(self, vocab, merges, special_tokens=("<|endoftext|>",)):
    # Lo que recibe
    self.vocab = vocab                       # número → pieza
    self.merges = list(merges)               # abreviaturas en orden
    self.special_tokens = list(special_tokens)
    # Lo que se prepara
    self.id_by_piece = {piece: token_id for token_id, piece in vocab.items()}
    self.merge_rank = {merge: rank for rank, merge in enumerate(self.merges)}
    self.special_token_set = set(self.special_tokens)
    self.ids_by_pretoken = {}
```

| Qué | Problema que resuelve | Ejemplo | Quién lo usa |
|---|---|---|---|
| `vocab` | Saber qué texto es cada número | `262 → b" the"` | `decode` |
| `merges` | Saber qué abreviaturas existen **y en qué orden** se inventaron | `[(Ġ,t), (h,e), …]` | se convierte en `merge_rank` |
| `special_tokens` | Que `<|endoftext|>` no se corte como texto normal | `["<|endoftext|>"]` | `encode` |
| `id_by_piece` | `vocab` va de número a pieza; `encode` necesita lo contrario | `b" the" → 262` | `encode_pretoken` |
| `merge_rank` | Saber si una pareja existe y cuál se aprendió antes, sin recorrer la lista | `(h,e) → 1`, `(T,h) → 387` | `apply_merges` |
| `special_token_set` | Preguntar «¿es una marca?» al instante | `{"<|endoftext|>"}` | `encode` |
| `ids_by_pretoken` | No traducir dos veces la misma palabra | `{" cat": [453]}` | `encode_pretoken` |

**Por qué merecen la pena** (medido con 2 MB de TinyStories):

| | Sin la ayuda | Con la ayuda |
|---|---|---|
| Buscar la fusión #9000, 2.000 veces | 0,25 s recorriendo `merges` | 0,00013 s con `merge_rank` (~2.000× más rápido) |
| Codificar 2 MB (482.660 palabras, solo 5.876 distintas) | ~3,1 s sin memoria | **0,35 s** con `ids_by_pretoken` (~9×) |

Ninguna ayuda cambia el resultado: todas lo hacen más rápido.

```
encode(" cat")
 ├─ special_token_set   ¿es una marca?                → no
 ├─ ids_by_pretoken     ¿ya traduje " cat"?           → no (primera vez)
 ├─ apply_merges        Ġ c a t
 │    ├─ merge_rank     candidatas Ġ+c #21, a+t #40    → aplica #21 → Ġc a t
 │    ├─ merge_rank     candidatas a+t #40, Ġc+a #782  → aplica #40 → Ġc at
 │    └─ merge_rank     candidata Ġc+at #196           → aplica     → Ġcat
 ├─ id_by_piece         b" cat"                       → 453
 └─ ids_by_pretoken     apunto " cat" → [453]

decode([453])
 └─ vocab               453 → b" cat"                 → " cat"
```

---

# ¿Cómo se eligen las candidatas? (y por qué no está `c+a`)

En la fábrica, `Ġ c a t` tiene como candidatas `Ġ+c #21` y `a+t #40`, pero **no** `c+a`.
Las candidatas salen de dos filtros:

```python
known_pairs = [pair for pair in adjacent_pairs(word) if pair in self.merge_rank]
```

1. **`adjacent_pairs(word)`**: todas las parejas vecinas de la palabra **tal como está ahora**.
   `Ġ c a t` → `(Ġ,c)`, `(c,a)`, `(a,t)`.
2. **`if pair in self.merge_rank`**: de esas, solo las que **están en la lista de
   abreviaturas aprendidas**.

| Pareja vecina | ¿En `merge_rank`? | ¿Candidata? |
|---|---|---|
| `(Ġ,c)` | sí, #21 | ✓ |
| `(c,a)` | **no existe** | ✗ |
| `(a,t)` | sí, #40 | ✓ |

**`c+a` no es candidata porque el entrenamiento nunca la aprendió.** No es que pierda: es
que no está en la lista.

### ¿Y por qué no se aprendió, si «ca» es común?

Lo medimos con TinyStories:

| Momento del entrenamiento | Veces que aparece `c+a` |
|---|---|
| Al empezar | 79.921, mucho, pero menos que `Ġ+c` (130.235) y `a+t` (104.203) |
| Tras la fusión #21 (`Ġ+c`) | **19.593**: en ` cat`, ` can` o ` came`, la `c` ya está pegada al espacio (`Ġc`), así que esas parejas pasan a ser `Ġc+a` |
| Al terminar | **0**: las palabras que aún la tenían (` scared` 6.370, ` became` 4.681, ` because` 4.564…) consiguieron sus propias abreviaturas por otro camino |

`c+a` nunca llegó a ser la pareja más frecuente de su ronda: primero le ganaron otras y luego
se quedó sin apariciones. Es una consecuencia del **orden**: las fusiones tempranas deciden qué
parejas siguen existiendo después.

Por eso, al codificar, `Ġ c a t` sigue el mismo camino que se siguió al entrenar:
`Ġ+c` → `a+t` → `Ġc+at`.

---

# Parte 2 — El código, en el mismo orden que la fábrica

## A · Entrenar y guardar

### `main` y `build_argument_parser` · [`__main__.py` L48–L79](../../src/llm/tokenizer/__main__.py#L48)

```python
def build_argument_parser():
    parser = argparse.ArgumentParser(prog="python -m llm.tokenizer", ...)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="entrena un tokenizador BPE")
    train.add_argument("--input", required=True, ...)
    train.add_argument("--vocab-size", required=True, type=int, ...)
    train.add_argument("--out", required=True, ...)
    train.set_defaults(run=run_train)          # ← qué función ejecuta este comando
    # … igual para encode (run_encode) y decode (run_decode)

def main():
    arguments = build_argument_parser().parse_args()
    try:
        arguments.run(arguments)               # llama a run_train, run_encode o run_decode
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
```

- `build_argument_parser` describe los tres comandos y sus opciones. `set_defaults(run=...)`
  asocia cada comando con la función que lo ejecuta.
- `main` lee lo que escribiste, llama a esa función y, si salta un error esperable, lo
  convierte en una línea `error: …` y devuelve 1, que es la forma de decirle a la terminal «falló».

### `run_train` y `print_training_progress` · [L20–L32](../../src/llm/tokenizer/__main__.py#L20)

```python
def print_training_progress(merges_done, merges_requested):
    if merges_done % 1000 == 0 or merges_done == merges_requested:
        print(f"  fusiones: {merges_done}/{merges_requested}", file=sys.stderr)

def run_train(arguments):
    started_at = time.perf_counter()
    vocab, merges = train_bpe(arguments.input, arguments.vocab_size, DEFAULT_SPECIAL_TOKENS,
                              print_training_progress)
    Tokenizer(vocab, merges).save(arguments.out)
    elapsed_seconds = time.perf_counter() - started_at
    print(f"Vocabulario de {len(vocab)} piezas guardado en {arguments.out} ({elapsed_seconds:.1f} s)")
```

`run_train` hace tres cosas: entrenar (la función del PR 2), crear un `Tokenizer` con el
resultado y guardarlo. `print_training_progress` se le **pasa** a `train_bpe` como un encargo:
«llámame tras cada fusión». Ella decide imprimir solo una de cada mil veces.

### El cambio en `bpe.py`: `on_progress` · [L192](../../src/llm/tokenizer/bpe.py#L192)

```python
        merges.append(best_pair)
        if on_progress is not None:
            on_progress(len(merges), number_of_merges)
```

Es el único cambio en el código del PR 2: un parámetro opcional. Si nadie lo pasa (como en los
tests), no hace nada.

## B · Qué queda en el disco

### `build_gpt2_byte_to_character` · [`gpt2_format.py` L26](../../src/llm/tokenizer/gpt2_format.py#L26)

```python
def build_gpt2_byte_to_character():
    visible_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_to_character = {byte: chr(byte) for byte in visible_bytes}
    next_free_character = 256
    for byte in range(256):
        if byte not in byte_to_character:
            byte_to_character[byte] = chr(next_free_character)
            next_free_character += 1
    return byte_to_character
```

**El problema:** queremos guardar las piezas en un fichero de texto, pero hay bytes que no se
ven (el espacio, el salto de línea) o que son medio carácter (el primer byte de una `ñ`).

**La solución de GPT-2:** dar a cada uno de los 256 bytes un carácter visible.
1. Los bytes que ya son visibles (de `!` a `~` y dos tramos de letras latinas) se quedan igual.
2. Los demás reciben, por orden, caracteres a partir del 256. El espacio (byte 32) cae en `Ġ` y
   el salto de línea (byte 10) en `Ċ`.

La tabla se calcula una vez al cargar el módulo (`BYTE_TO_CHARACTER`), junto con su inversa
(`CHARACTER_TO_BYTE`).

### `piece_to_visible_text` y `visible_text_to_piece` · [L46–L53](../../src/llm/tokenizer/gpt2_format.py#L46)

```python
def piece_to_visible_text(piece):
    return "".join(BYTE_TO_CHARACTER[byte] for byte in piece)       # b" the" → "Ġthe"

def visible_text_to_piece(text):
    return bytes(CHARACTER_TO_BYTE[character] for character in text) # "Ġthe" → b" the"
```

Aplican la tabla byte a byte, en un sentido y en el otro.

### `Tokenizer.save` → `save_vocab_and_merges` · [L56](../../src/llm/tokenizer/gpt2_format.py#L56)

```python
def save_vocab_and_merges(directory, vocab, merges):
    directory.mkdir(parents=True, exist_ok=True)
    visible_vocab = {piece_to_visible_text(piece): token_id for token_id, piece in sorted(vocab.items())}
    (directory / "vocab.json").write_text(json.dumps(visible_vocab, ensure_ascii=False, indent=0))
    merge_lines = [f"{piece_to_visible_text(left)} {piece_to_visible_text(right)}" for left, right in merges]
    (directory / "merges.txt").write_text("\n".join(["#version: 0.2", *merge_lines]) + "\n")
```

- Crea la carpeta si no existe.
- `vocab.json`: cada pieza, ya visible, con su número: `{"Ġthe": 262, …}`.
- `merges.txt`: una cabecera y una fusión por línea (`Ġ t`, `h e`…), **en orden**.

`Tokenizer.save` solo llama a esta función con su vocabulario y sus fusiones.

## C · Cargar

### `Tokenizer.from_dir` → `load_vocab_and_merges` · [L73](../../src/llm/tokenizer/gpt2_format.py#L73)

```python
def load_vocab_and_merges(directory):
    visible_vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    vocab = {token_id: visible_text_to_piece(text) for text, token_id in visible_vocab.items()}

    merges = []
    for line in (directory / "merges.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#version"):
            continue
        left_text, right_text = line.split(" ")
        merges.append((visible_text_to_piece(left_text), visible_text_to_piece(right_text)))
    return vocab, merges
```

Es lo contrario de guardar: lee, quita el disfraz y devuelve bytes. Fíjate en el truco de
`line.split(" ")`: como el espacio de verdad se escribe `Ġ`, el único espacio de cada línea es
el que separa las dos mitades. `from_dir` llama a esta función y con el resultado crea un `Tokenizer`.

### `Tokenizer.__init__` · [`tokenizer.py` L26](../../src/llm/tokenizer/tokenizer.py#L26)

```python
        self.id_by_piece = {piece: token_id for token_id, piece in vocab.items()}
        self.merge_rank = {merge: rank for rank, merge in enumerate(self.merges)}
        self.special_token_set = set(self.special_tokens)
        self.ids_by_pretoken = {}
```

Prepara tres tablas una sola vez, para que codificar sea rápido:
- `id_by_piece`: el diccionario al revés (pieza → número), para el último paso de encode.
- `merge_rank`: cada fusión con su posición (`(Ġ,t)` → 0, `(h,e)` → 1…), para elegir qué aplicar.
- `ids_by_pretoken`: una memoria de palabras ya codificadas. Empieza vacía.

## D · Codificar

### `encode` y `encode_pretoken` · [L48–L63](../../src/llm/tokenizer/tokenizer.py#L48)

```python
    def encode(self, text):
        token_ids = []
        for chunk in split_on_special_tokens(text, self.special_tokens):     # D1
            if chunk in self.special_token_set:
                token_ids.append(self.id_by_piece[chunk.encode("utf-8")])   # marca → su número
                continue
            for pretoken in pretokenize(chunk):                             # D2
                token_ids.extend(self.encode_pretoken(pretoken))
        return token_ids

    def encode_pretoken(self, pretoken):
        if pretoken not in self.ids_by_pretoken:                            # ¿ya la vi?
            pieces = self.apply_merges(split_into_bytes(pretoken))          # D3
            self.ids_by_pretoken[pretoken] = [self.id_by_piece[piece] for piece in pieces]  # D4
        return self.ids_by_pretoken[pretoken]
```

- `encode` reparte el trabajo: aparta las marcas (que pasan directamente a su número), corta
  en palabras y le pasa cada palabra a `encode_pretoken`.
- `encode_pretoken` mira primero la memoria. Si la palabra es nueva, la parte en bytes, le
  aplica las abreviaturas, cambia las piezas por números y lo apunta. Si ya la vio, devuelve lo
  apuntado. En un libro, ` the` sale miles de veces y se calcula **una**.

### `apply_merges` · [L65](../../src/llm/tokenizer/tokenizer.py#L65)

```python
    def apply_merges(self, word):
        while len(word) > 1:
            known_pairs = [pair for pair in adjacent_pairs(word) if pair in self.merge_rank]
            if not known_pairs:
                break
            earliest_learned_pair = min(known_pairs, key=self.merge_rank.__getitem__)
            word = merge_pair_in_word(word, earliest_learned_pair)
        return word
```

Mientras la palabra tenga más de una pieza:
1. Mira sus parejas vecinas (`adjacent_pairs`, del PR 2) y se queda con las que **están en la lista**.
2. Si no hay ninguna, termina.
3. Si hay varias, `min(..., key=rango)` elige **la que se aprendió antes**.
4. La fusiona (`merge_pair_in_word`, del PR 2) y vuelve a empezar.

**¿Por qué la más antigua y no la más frecuente?** Porque aquí no contamos nada: **repetimos
lo que pasó al entrenar**. Al entrenar, `h+e` se fusionó antes que `T+h`. Respetar el orden da
exactamente los mismos cortes que vio el entrenamiento.

## E · Decodificar

### `decode` · [L82](../../src/llm/tokenizer/tokenizer.py#L82)

```python
    def decode(self, token_ids):
        unknown_ids = [token_id for token_id in token_ids if token_id not in self.vocab]
        if unknown_ids:
            raise ValueError(f"Ids que no están en el vocabulario: {unknown_ids}")
        all_bytes = b"".join(self.vocab[token_id] for token_id in token_ids)
        return all_bytes.decode("utf-8", errors="replace")
```

1. Comprueba que todos los números existen. Si alguno no existe, da un error que dice cuál.
2. Cambia cada número por sus bytes y los **pega**.
3. Lee los bytes como texto. Con `errors="replace"`, si algo no forma un carácter válido
   (como el número 195, que es solo media `ñ`), pone `�` en vez de romperse.

## F · Desde la terminal

### `run_encode` y `run_decode` · [L35–L45](../../src/llm/tokenizer/__main__.py#L35)

```python
def run_encode(arguments):
    tokenizer = Tokenizer.from_dir(arguments.tokenizer)
    token_ids = tokenizer.encode(arguments.text)
    print(" ".join(str(token_id) for token_id in token_ids))                       # línea 1: números
    print(" | ".join(piece_to_visible_text(tokenizer.vocab[token_id]) for token_id in token_ids))  # línea 2: piezas

def run_decode(arguments):
    tokenizer = Tokenizer.from_dir(arguments.tokenizer)
    print(tokenizer.decode(arguments.token_ids))
```

Cada comando carga el tokenizador (bloque C), llama a `encode` o `decode` (bloques D y E) e
imprime el resultado. `run_encode` imprime dos líneas: los números, que es lo que verá el
modelo, y las piezas, para que tú veas dónde cortó.
