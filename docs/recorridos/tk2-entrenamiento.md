# Recorrido — TK-tokenizador-bpe-2: entrenamiento BPE

> Código: [`src/llm/tokenizer/bpe.py`](../../src/llm/tokenizer/bpe.py) · PR #7 · Ficha: [Entrenar el tokenizador](../sistema/casos-de-uso/entrenar-tokenizador.md)

**La idea en una imagen.** Copiar miles de cuentos a mano es lento, así que inventas
abreviaturas: buscas la combinación de letras que más se repite, le das un símbolo propio
y repites. «Entrenar» es decidir qué abreviaturas merece la pena crear.

Este documento tiene dos partes:

1. **La fábrica**: un texto real pasando por cada función, estación por estación.
2. **El código**: cada función con su explicación en llano.

---

# Parte 1 — La fábrica: de la entrada al producto

Puedes ejecutarla tú, también con tu propio texto:

```bash
uv run python scripts/fabrica_entrenamiento.py
uv run python scripts/fabrica_entrenamiento.py "el gato y el pato" 5
```

Salida real con el texto de ejemplo (el espacio se ve como `␣`):

```text
ENTRADA: 'the cat sat. the cat ran.<|endoftext|>the hat'

━━ Estación 1 · split_on_special_tokens ━━
   aparta las marcas de fin de cuento

   'the cat sat. the cat ran.'
   '<|endoftext|>'
   'the hat'

━━ Estación 2 · pretokenize ━━
   corta cada trozo en palabras (las marcas se saltan)

   'the cat sat. the cat ran.' → ['the', '␣cat', '␣sat', '.', '␣the', '␣cat', '␣ran', '.']
   '<|endoftext|>'        → (marca: no se corta ni se cuenta)
   'the hat'              → ['the', '␣hat']

━━ Estación 3 · count_word_frequencies (+ split_into_bytes) ━━
   cuenta cada palabra distinta y la parte en bytes

   t h e            × 2
   ␣ c a t          × 2
   .                × 2
   ␣ s a t          × 1
   ␣ t h e          × 1
   ␣ r a n          × 1
   ␣ h a t          × 1

━━ Estación 4 · adjacent_pairs → pick_most_frequent_pair → merge_pair_in_word ━━
   ronda a ronda: contar parejas, elegir la ganadora, fusionarla

   Ronda 1
     parejas más frecuentes: (a,t)=4, (t,h)=3, (h,e)=3, (c,a)=2
     gana: a + t → «at»
     palabras ahora: t h e | ␣ c at | ␣ s at | . | ␣ t h e | ␣ r a n | ␣ h at
   Ronda 2
     parejas más frecuentes: (t,h)=3, (h,e)=3, (c,at)=2, (␣,c)=2
     gana: t + h → «th»
     palabras ahora: th e | ␣ c at | ␣ s at | . | ␣ th e | ␣ r a n | ␣ h at
   Ronda 3
     parejas más frecuentes: (th,e)=3, (c,at)=2, (␣,c)=2, (s,at)=1
     gana: th + e → «the»
     palabras ahora: the | ␣ c at | ␣ s at | . | ␣ the | ␣ r a n | ␣ h at
   Ronda 4
     parejas más frecuentes: (c,at)=2, (␣,c)=2, (s,at)=1, (r,a)=1
     gana: c + at → «cat»
     palabras ahora: the | ␣ cat | ␣ s at | . | ␣ the | ␣ r a n | ␣ h at
   Ronda 5
     parejas más frecuentes: (␣,cat)=2, (s,at)=1, (r,a)=1, (h,at)=1
     gana: ␣ + cat → «␣cat»
     palabras ahora: the | ␣cat | ␣ s at | . | ␣ the | ␣ r a n | ␣ h at
   Ronda 6
     parejas más frecuentes: (s,at)=1, (r,a)=1, (h,at)=1, (a,n)=1
     gana: s + at → «sat»
     palabras ahora: the | ␣cat | ␣ sat | . | ␣ the | ␣ r a n | ␣ h at

━━ Estación 5 · learn_merges (versión rápida) ━━
   hace todo lo de la estación 4 de golpe, revisando solo lo que cambia

   a+t, t+h, th+e, c+at, ␣+cat, s+at
   ¿Igual que ronda a ronda? sí

━━ Estación 6 · build_vocab ━━
   numera las piezas: bytes, marcas y fusiones

   0–255  → los 256 bytes (p. ej. 116 = 't', 32 = '␣')
   256    → '<|endoftext|>'
   257    → 'at'
   258    → 'th'
   259    → 'the'
   260    → 'cat'
   261    → '␣cat'
   262    → 'sat'

━━ Estación 7 · train_bpe ━━
   la función que usarás: todo lo anterior a partir de un fichero

   train_bpe(entrada.txt, vocab_size=263)
   → 263 piezas · fusiones: a+t, t+h, th+e, c+at, ␣+cat, s+at

PRODUCTO: un vocabulario de 263 piezas; las nuevas son 'at', 'th', 'the', 'cat', '␣cat', 'sat'
```

## Qué mirar en cada estación

| Estación | Función | Entra | Sale | Lo interesante |
|---|---|---|---|---|
| 1 | `split_on_special_tokens` | el texto entero | 3 trozos | La marca `<|endoftext|>` queda aparte: el final de un cuento nunca se pega al principio del siguiente. |
| 2 | `pretokenize` | cada trozo | palabras | El espacio va **delante**: `the` (inicio de frase) y `␣the` (en medio) son palabras distintas. |
| 3 | `count_word_frequencies` + `split_into_bytes` | palabras | palabras únicas en bytes, con su cuenta | `␣cat` aparece 2 veces pero se guarda **una**, con «× 2». |
| 4 | `adjacent_pairs` → `pick_most_frequent_pair` → `merge_pair_in_word` | palabras en piezas | una fusión por ronda | Ronda 1: `(a,t)` sale 4 veces (c**at**, s**at**, h**at** ×2… contando frecuencias). Ronda 2: **empate** a 3 entre `(t,h)` y `(h,e)`; gana `(t,h)` porque `t` va después de `h`. Ronda 3: `th+e` = `the`, que ya es una palabra entera. |
| 5 | `learn_merges` | lo mismo que la 4 | las mismas 6 fusiones | Hace la estación 4 de golpe y más rápido; el «¿igual?» lo comprueba. |
| 6 | `build_vocab` | fusiones | piezas numeradas | 0–255 bytes, 256 la marca, 257+ cada fusión **en orden**. |
| 7 | `train_bpe` | un fichero | vocabulario + fusiones | La función que usarás: lee el fichero y encadena 1→6. |

**Producto final:** 263 piezas. Las nuevas son `at`, `th`, `the`, `cat`, `␣cat` y `sat`: justo
lo que más se repetía en el texto.

---

# Parte 2 — El código, función por función

## 1. La regla para cortar en palabras · [L41](../../src/llm/tokenizer/bpe.py#L41)

```python
GPT2_PRETOKENIZE_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
```

Una lista de «tipos de trozo» separados por `|` («o»):

| Trozo | Qué atrapa | Ejemplo |
|---|---|---|
| `'(?:[sdmt]\|ll\|ve\|re)` | contracciones inglesas | `'s`, `'ll` |
| ` ?\p{L}+` | espacio opcional + letras | `␣world` |
| ` ?\p{N}+` | espacio opcional + números | `␣2024` |
| ` ?[^\s\p{L}\p{N}]+` | espacio opcional + símbolos | `!`, `␣...` |
| `\s+(?!\S)` y `\s+` | espacios sobrantes | `"   "` |

El «espacio opcional delante» es lo que pega el espacio a la palabra siguiente.

## 2. Apartar las marcas · `split_on_special_tokens` · [L52](../../src/llm/tokenizer/bpe.py#L52)

```python
def split_on_special_tokens(text, special_tokens):
    if not special_tokens:
        return [text] if text else []
    longest_first = sorted(special_tokens, key=len, reverse=True)
    pattern = "(" + "|".join(regex.escape(token) for token in longest_first) + ")"
    return [chunk for chunk in regex.split(pattern, text) if chunk]
```

- `longest_first`: la marca más larga se busca primero, para no partirla en dos cortas.
- `pattern`: los paréntesis le dicen a `split` «conserva la marca en el resultado».
- Última línea: corta y tira los trozos vacíos.

## 3. Palabras y bytes · `pretokenize` · `split_into_bytes` · [L68](../../src/llm/tokenizer/bpe.py#L68)

```python
def pretokenize(text):
    return _GPT2_PRETOKENIZE_REGEX.findall(text)

def split_into_bytes(text):
    return tuple(bytes([byte]) for byte in text.encode("utf-8"))
```

- `pretokenize`: aplica la regla. `"Hello, world!"` → `["Hello", ",", "␣world", "!"]`.
- `split_into_bytes`: desarma una palabra en ladrillos. `"␣the"` → `(b" ", b"t", b"h", b"e")`.
  La `b` significa «bytes». Una letra es 1 byte, una `ñ` 2 y un emoji 4: con bytes, **cualquier**
  texto funciona.

## 4. Contar cada palabra una vez · `count_word_frequencies` · [L81](../../src/llm/tokenizer/bpe.py#L81)

```python
def count_word_frequencies(text, special_tokens):
    special_token_set = set(special_tokens)
    pretoken_counts = Counter()
    for chunk in split_on_special_tokens(text, special_tokens):
        if chunk in special_token_set:
            continue                      # las marcas no se cuentan → nunca se fusionan
        pretoken_counts.update(pretokenize(chunk))
    return {split_into_bytes(pretoken): count for pretoken, count in pretoken_counts.items()}
```

`Counter` lleva la cuenta de cuántas veces aparece cada cosa. En TinyStories hay millones de
palabras pero solo 13.111 distintas: trabajar con la lista de distintas es muchísimo más barato.

## 5. Fusionar una pareja en una palabra · `merge_pair_in_word` · [L101](../../src/llm/tokenizer/bpe.py#L101)

```python
def merge_pair_in_word(word, pair):
    left, right = pair
    merged_pieces = []
    position = 0
    while position < len(word):
        is_pair_here = (
            position + 1 < len(word) and word[position] == left and word[position + 1] == right
        )
        if is_pair_here:
            merged_pieces.append(left + right)   # pega las dos piezas
            position += 2                        # y salta ambas
        else:
            merged_pieces.append(word[position])
            position += 1
    return tuple(merged_pieces)
```

Un dedo que avanza por la palabra: si ve la pareja, la pega y salta dos; si no, copia y
avanza uno. `n e w e s t` con `(s,t)` → `n e w e st`.

## 6. Parejas vecinas y la ganadora · [L122](../../src/llm/tokenizer/bpe.py#L122)

```python
def adjacent_pairs(word):
    return list(zip(word, word[1:]))

def pick_most_frequent_pair(pair_counts):
    return max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
```

- `zip(word, word[1:])` empareja cada pieza con la siguiente: `l o w` → `(l,o)`, `(o,w)`.
- El máximo de `(cuántas veces, pareja)`: primero manda el número y, **solo si empatan**, la
  pareja por orden alfabético. Es el desempate de la ronda 2 de la fábrica.

## 7. La versión de libro · `learn_merges_naive` · [L136](../../src/llm/tokenizer/bpe.py#L136)

```python
def learn_merges_naive(word_frequencies, number_of_merges):
    words = dict(word_frequencies)
    merges = []
    for _ in range(number_of_merges):
        pair_counts = Counter()
        for word, frequency in words.items():          # ← recuenta TODO cada ronda
            for pair in adjacent_pairs(word):
                pair_counts[pair] += frequency
        if not pair_counts:
            break
        best_pair = pick_most_frequent_pair(pair_counts)
        merges.append(best_pair)
        words = {merge_pair_in_word(word, best_pair): frequency for word, frequency in words.items()}
    return merges
```

Es exactamente la estación 4 de la fábrica. Clara, pero recuenta las 13.111 palabras en cada
una de las ~10.000 rondas: unos 7 minutos con TinyStories.

## 8. La versión rápida · `learn_merges` · [L157](../../src/llm/tokenizer/bpe.py#L157)

**Preparación (una sola vez):** contar todas las parejas y montar un **índice** de en qué
palabras está cada pareja, como el índice al final de un libro.

```python
    pair_counts = Counter()
    words_containing_pair = defaultdict(set)
    for word_index, word in enumerate(words):
        for pair in adjacent_pairs(word):
            pair_counts[pair] += frequencies[word_index]
            words_containing_pair[pair].add(word_index)
```

**Cada ronda:** elegir la ganadora y visitar **solo** las palabras que la contienen.

```python
        for word_index in list(words_containing_pair[best_pair]):   # solo las afectadas
            old_word = words[word_index]
            new_word = merge_pair_in_word(old_word, best_pair)
            frequency = frequencies[word_index]

            for pair in adjacent_pairs(old_word):      # restar sus parejas viejas
                pair_counts[pair] -= frequency
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                words_containing_pair[pair].discard(word_index)
            for pair in adjacent_pairs(new_word):      # sumar las nuevas
                pair_counts[pair] += frequency
                words_containing_pair[pair].add(word_index)

            words[word_index] = new_word
```

En la ronda 4 de la fábrica (fusionar `c+at`) solo se toca `␣ c at`, que aparece 2 veces: se
restan 2 a `(␣,c)` y a `(c,at)` y se suman 2 a `(␣,cat)`. Lo demás ni se mira. Con TinyStories:
**16 s** en vez de ~7 min, y el test comprueba que el resultado es idéntico.

## 9. Numerar las piezas · `build_vocab` · [L210](../../src/llm/tokenizer/bpe.py#L210)

```python
def build_vocab(special_tokens, merges):
    vocab = {byte: bytes([byte]) for byte in range(NUMBER_OF_BYTE_VALUES)}   # 0–255
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")                    # 256
    for left, right in merges:
        vocab[len(vocab)] = left + right                                     # 257, 258, …
    return vocab
```

`len(vocab)` = «cuántas hay ya», así que cada pieza recibe el siguiente número libre.

## 10. La función que usarás · `train_bpe` · [L230](../../src/llm/tokenizer/bpe.py#L230)

```python
def train_bpe(input_path, vocab_size, special_tokens=DEFAULT_SPECIAL_TOKENS):
    minimum_vocab_size = NUMBER_OF_BYTE_VALUES + len(special_tokens)
    if vocab_size < minimum_vocab_size:
        raise ValueError(f"vocab_size={vocab_size} es demasiado pequeño: ...")

    text = read_training_text(Path(input_path))          # avisa si no existe o no es UTF-8
    word_frequencies = count_word_frequencies(text, special_tokens)
    merges = learn_merges(word_frequencies, vocab_size - minimum_vocab_size)
    return build_vocab(special_tokens, merges), merges
```

Se lee como una receta: comprobar que cabe → leer → contar → aprender fusiones → numerar.
