# Recorrido — TK-tokenizador-bpe-3: texto → números → texto

> Código: [`tokenizer.py`](../../src/llm/tokenizer/tokenizer.py) · [`gpt2_format.py`](../../src/llm/tokenizer/gpt2_format.py) · [`__main__.py`](../../src/llm/tokenizer/__main__.py) · PR #8
> Fichas: [Tokenizar texto](../sistema/casos-de-uso/tokenizar-texto.md) · [Formato del tokenizador](../sistema/infraestructura/formato-tokenizador.md)

**La idea en una imagen.** En el PR 2 inventamos las abreviaturas y las apuntamos en una
lista, en orden. Ahora toca **usarlas**. A una frase nueva le aplicamos esas mismas
abreviaturas, en el mismo orden, y cada pieza resultante se cambia por su número en el
diccionario. Para volver, cambiamos cada número por sus letras y las pegamos.

---

# Parte 1 — La fábrica: entra una frase, salen números y vuelve la frase

```bash
uv run python scripts/fabrica_tokenizer.py
uv run python scripts/fabrica_tokenizer.py "tu propia frase"
```

Salida real con el tokenizador entrenado en TinyStories. El espacio se ve como `Ġ`, igual
que en `vocab.json`. `#N` es el **rango** de una fusión: la N-ésima que se aprendió.

```text

━━ Estación 0 · Tokenizer.from_dir ━━
   carga vocab.json y merges.txt

   10000 piezas · 9743 fusiones con su rango (0 = Ġ+t, 1 = h+e, …)

ENTRADA: 'The cat sat.<|endoftext|>Lily smiled!'

━━ Estación 1 · split_on_special_tokens ━━
   aparta las marcas de fin de cuento

   'The cat sat.'
   '<|endoftext|>'
   'Lily smiled!'

━━ Estación 2 · pretokenize ━━
   corta cada trozo en palabras

   'The cat sat.'   → ['The', 'Ġcat', 'Ġsat', '.']
   '<|endoftext|>'  → marca: va directa a su id, sin fusiones
   'Lily smiled!'   → ['Lily', 'Ġsmiled', '!']

━━ Estación 3 · split_into_bytes → apply_merges ━━
   cada palabra: a bytes, y fusionar la pareja de rango más bajo hasta que no quede ninguna

   «The»   empieza: T h e
      candidatas [h+e#1, T+h#387] → aplica #1: T he
      candidatas [T+he#158] → aplica #158: The
      final: The

   «Ġcat»   empieza: Ġ c a t
      candidatas [Ġ+c#21, a+t#40] → aplica #21: Ġc a t
      candidatas [a+t#40, Ġc+a#782] → aplica #40: Ġc at
      candidatas [Ġc+at#196] → aplica #196: Ġcat
      final: Ġcat

   «Ġsat»   empieza: Ġ s a t
      candidatas [Ġ+s#3, a+t#40, s+a#7362] → aplica #3: Ġs a t
      candidatas [Ġs+a#35, a+t#40] → aplica #35: Ġsa t
      candidatas [Ġsa+t#835] → aplica #835: Ġsat
      final: Ġsat

   «.»   empieza: .
      final: .

   «Lily»   empieza: L i l y
      candidatas [i+l#58, l+y#203] → aplica #58: L il y
      candidatas [il+y#105] → aplica #105: L ily
      candidatas [L+ily#414] → aplica #414: Lily
      final: Lily

   «Ġsmiled»   empieza: Ġ s m i l e d
      candidatas [Ġ+s#3, e+d#7, l+e#46, i+l#58, s+m#6722] → aplica #3: Ġs m i l e d
      candidatas [e+d#7, l+e#46, i+l#58, Ġs+m#147] → aplica #7: Ġs m i l ed
      candidatas [i+l#58, Ġs+m#147, l+ed#888] → aplica #58: Ġs m il ed
      candidatas [Ġs+m#147, il+ed#297] → aplica #147: Ġsm il ed
      candidatas [il+ed#297] → aplica #297: Ġsm iled
      candidatas [Ġsm+iled#307] → aplica #307: Ġsmiled
      final: Ġsmiled

   «!»   empieza: !
      final: !


━━ Estación 4 · id_by_piece (dentro de encode) ━━
   cada pieza final → su número

   The              → 415
   Ġcat             → 453
   Ġsat             → 1092
   .                → 46
   <|endoftext|>    → 256
   Lily             → 671
   Ġsmiled          → 564
   !                → 33

PRODUCTO de encode: [415, 453, 1092, 46, 256, 671, 564, 33]

━━ Estación 5 · decode ━━
   el camino de vuelta: números → bytes → texto

   bytes pegados: b'The cat sat.<|endoftext|>Lily smiled!'
   texto:         'The cat sat.<|endoftext|>Lily smiled!'
   ¿idéntico a la entrada? sí
```

## Qué mirar en cada estación

| Estación | Función | Entra | Sale | Lo interesante |
|---|---|---|---|---|
| 0 | `Tokenizer.from_dir` | la carpeta | vocabulario + fusiones con su rango | El rango es la posición en `merges.txt`: `Ġ+t` es la #0 porque fue la primera que se aprendió. |
| 1 | `split_on_special_tokens` | la frase | 3 trozos | Igual que al entrenar. |
| 2 | `pretokenize` | cada trozo | palabras | Igual que al entrenar. La marca de fin de cuento no se corta. |
| 3 | `split_into_bytes` → `apply_merges` | una palabra | sus piezas finales | **El corazón.** Aquí no se cuenta nada. De las parejas presentes que estén en la lista, se aplica la **más antigua** (rango más bajo). Mira `«The»`: están `h+e` (#1) y `T+h` (#387); gana `h+e` aunque `T` vaya primero. Luego `T+he` (#158) → `The`. |
| 4 | `id_by_piece` | piezas | números | `Ġcat` → 453 = 257 + 196: el id de una fusión es 257 + su rango. |
| 5 | `decode` | números | la frase | Cada número → sus bytes; se pegan y se leen como texto. Sale idéntica. |

**Producto:** `[415, 453, 1092, 46, 256, 671, 564, 33]`: 8 números para 37 caracteres.

## Fíjate también

- **`Ġsmiled` necesita 6 fusiones.** En la tercera ronda están `i+l` (#58) y `l+ed` (#888).
  Las dos encajan, pero gana `i+l` por ser más antigua, y eso decide que la palabra acabe
  como `Ġsm` + `iled` → `Ġsmiled`.
- **Palabras raras.** `hepatotoxicity`, que no sale en ningún cuento, se parte en 7 piezas:
  `Ġhe p at oto x ic ity`. Lo frecuente queda entero y lo raro, troceado, como predijimos.
- **Español y emojis.** `Canción ñ 🐈` se parte casi en bytes sueltos: `Can c i Ã ³ n Ġ Ã ± Ġ ð Ł Ĳ Ī`.
  La `ó` son 2 bytes (`Ã ³` en la escritura de GPT-2), la `ñ` otros 2 y el gato 4. El
  tokenizador nunca vio español, así que no aprendió abreviaturas para él. Aun así, la frase
  vuelve idéntica.

---

# Parte 2 — El código, función por función

## 1. Escribir bytes como texto · `gpt2_format.py` · [L26](../../src/llm/tokenizer/gpt2_format.py#L26)

```python
def build_gpt2_byte_to_character() -> dict[int, str]:
    visible_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_to_character = {byte: chr(byte) for byte in visible_bytes}
    next_free_character = NUMBER_OF_BYTE_VALUES
    for byte in range(NUMBER_OF_BYTE_VALUES):
        if byte not in byte_to_character:
            byte_to_character[byte] = chr(next_free_character)
            next_free_character += 1
    return byte_to_character
```

**El problema:** queremos guardar las piezas en un fichero de texto, pero hay bytes que no se
ven (el espacio, el salto de línea) o que son medio carácter (el primer byte de una `ñ`).

**La solución de GPT-2:** dar a cada uno de los 256 bytes un carácter visible.
- Los bytes que ya son visibles (de `!` a `~`, y dos tramos de letras latinas) se quedan igual.
- Los demás se asignan a caracteres a partir del 256, por orden. El espacio (byte 32) cae en `Ġ`
  y el salto de línea (byte 10) en `Ċ`.

Por eso `vocab.json` está lleno de `Ġ`: es el espacio disfrazado.

## 2. Guardar y cargar · [L56](../../src/llm/tokenizer/gpt2_format.py#L56) · [L73](../../src/llm/tokenizer/gpt2_format.py#L73)

```python
def save_vocab_and_merges(directory, vocab, merges):
    visible_vocab = {piece_to_visible_text(piece): token_id for token_id, piece in sorted(vocab.items())}
    (directory / "vocab.json").write_text(json.dumps(visible_vocab, ensure_ascii=False, indent=0))
    merge_lines = [f"{piece_to_visible_text(left)} {piece_to_visible_text(right)}" for left, right in merges]
    (directory / "merges.txt").write_text("\n".join(["#version: 0.2", *merge_lines]) + "\n")
```

- `vocab.json`: `{"Ġthe": 262, "Ġcat": 453, …}`, cada pieza visible con su número.
- `merges.txt`: una fusión por línea (`Ġ t`, `h e`…). **El orden de las líneas es el rango.**

Cargar hace lo contrario. Fíjate en el truco de [la L86](../../src/llm/tokenizer/gpt2_format.py#L86)
(`line.split(" ")`): como el espacio de verdad se escribe `Ġ`, el único espacio de cada línea
es el que separa las dos mitades.

## 3. Prepararse para codificar · `Tokenizer.__init__` · [L26](../../src/llm/tokenizer/tokenizer.py#L26)

```python
        self.id_by_piece = {piece: token_id for token_id, piece in vocab.items()}
        self.merge_rank = {merge: rank for rank, merge in enumerate(self.merges)}
        self.special_token_set = set(self.special_tokens)
        self.ids_by_pretoken = {}
```

Tres tablas que se preparan una sola vez:
- `id_by_piece`: el diccionario al revés (pieza → número), para la estación 4.
- `merge_rank`: cada fusión con su posición en la lista (`(Ġ,t)` → 0, `(h,e)` → 1…), para la estación 3.
- `ids_by_pretoken`: una memoria de palabras ya codificadas. `Ġthe` se calcula una vez y se reutiliza.

## 4. Codificar · `encode` · [L48](../../src/llm/tokenizer/tokenizer.py#L48)

```python
    def encode(self, text):
        token_ids = []
        for chunk in split_on_special_tokens(text, self.special_tokens):
            if chunk in self.special_token_set:
                token_ids.append(self.id_by_piece[chunk.encode("utf-8")])   # marca → su id
                continue
            for pretoken in pretokenize(chunk):
                token_ids.extend(self.encode_pretoken(pretoken))
        return token_ids

    def encode_pretoken(self, pretoken):
        if pretoken not in self.ids_by_pretoken:                            # ¿ya la vi?
            pieces = self.apply_merges(split_into_bytes(pretoken))
            self.ids_by_pretoken[pretoken] = [self.id_by_piece[piece] for piece in pieces]
        return self.ids_by_pretoken[pretoken]
```

Son las estaciones 1, 2 y 4 de la fábrica: separar las marcas, cortar en palabras y, para cada
palabra, cambiar sus piezas por números (con memoria).

## 5. Aplicar las abreviaturas · `apply_merges` · [L65](../../src/llm/tokenizer/tokenizer.py#L65)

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

Es la estación 3. Mientras la palabra tenga más de una pieza:
1. Mira sus parejas vecinas (con el mismo `adjacent_pairs` del PR 2) y se queda con las que
   **están en la lista** de fusiones.
2. Si no hay ninguna, termina.
3. Si hay varias, `min(..., key=rango)` elige **la que se aprendió antes**.
4. La fusiona con el mismo `merge_pair_in_word` del PR 2, y vuelve a empezar.

**¿Por qué la más antigua y no la más frecuente?** Porque aquí ya no contamos nada:
**repetimos lo que pasó al entrenar**. Durante el entrenamiento, `h+e` se fusionó antes que
`T+h`. Así que, en cualquier palabra donde estén las dos, `h+e` ya estaba hecha cuando le tocó
el turno a `T+h`. Respetar ese orden da exactamente los mismos cortes que vio el entrenamiento.

## 6. Decodificar · `decode` · [L82](../../src/llm/tokenizer/tokenizer.py#L82)

```python
    def decode(self, token_ids):
        unknown_ids = [token_id for token_id in token_ids if token_id not in self.vocab]
        if unknown_ids:
            raise ValueError(f"Ids que no están en el vocabulario: {unknown_ids}")
        all_bytes = b"".join(self.vocab[token_id] for token_id in token_ids)
        return all_bytes.decode("utf-8", errors="replace")
```

- Primero comprueba que todos los números existen. Si alguno no existe, da un error que dice cuáles.
- Cambia cada número por sus bytes y los **pega** (`b"".join`).
- Lee los bytes como texto UTF-8. Con `errors="replace"`, si un trozo no forma un carácter
  válido (por ejemplo, solo el primer byte de una `ñ`), pone `�` en vez de romperse. Esto
  importará cuando el modelo genere texto y se equivoque.

## 7. Los comandos · `__main__.py` · [L25](../../src/llm/tokenizer/__main__.py#L25)

```python
def run_train(arguments):
    started_at = time.perf_counter()
    vocab, merges = train_bpe(arguments.input, arguments.vocab_size, DEFAULT_SPECIAL_TOKENS,
                              print_training_progress)
    Tokenizer(vocab, merges).save(arguments.out)
    ...

def run_encode(arguments):
    tokenizer = Tokenizer.from_dir(arguments.tokenizer)
    token_ids = tokenizer.encode(arguments.text)
    print(" ".join(str(token_id) for token_id in token_ids))                       # línea 1: números
    print(" | ".join(piece_to_visible_text(tokenizer.vocab[token_id]) for token_id in token_ids))  # línea 2: piezas
```

Cada comando es una función corta: carga, llama a lo de arriba e imprime.

`print_training_progress` es la novedad en `train_bpe`. El entrenamiento la llama después de
cada fusión, y el comando solo imprime cada 1000.

En [`main`](../../src/llm/tokenizer/__main__.py#L71), los errores esperables (un fichero que no
existe, un tamaño demasiado pequeño) se convierten en un mensaje `error: …` con código de
salida 1, sin la traza de Python.
