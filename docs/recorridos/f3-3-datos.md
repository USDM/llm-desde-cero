# Recorrido — TK-gpu-3: todos los cuentos de TinyStories

> 🎬 **Explicación visual principal**: [`docs/visual/datos.html`](../visual/datos.html) (se regenera con `uv run python scripts/visual_datos.py`).
>
> Código: [`training/data.py`](../../src/llm/training/data.py) (`prepare_token_files`, `story_end_offsets`, `encode_file_in_parallel`, `encode_in_parallel`) · [`data.py`](../../src/llm/data.py) (`--workers`, `--validation-from`) · [`scripts/descargar_tinystories.sh`](../../scripts/descargar_tinystories.sh) (`--train`) · Issue #41 · Ficha: [Preparar los datos](../sistema/casos-de-uso/preparar-datos.md) v2

**En una frase.** El fichero de 2,23 GB se corta en 32 trozos que acaban justo después de un fin de cuento. Cuatro procesos leen cada uno su trozo del disco, lo tokenizan y lo devuelven en orden. El resultado es idéntico al de hacerlo de una vez: 541,6 M tokens en 141 s. La validación es la de siempre, copiada byte a byte.

## Cómo se preparó (parada parcial, hecha en esta máquina)

```bash
./scripts/descargar_tinystories.sh --train                        # 22 s
uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \
    --input data/TinyStoriesV2-GPT4-train.txt --out data/tinystories-full \
    --validation-from data/tinystories-valid/val.npy --workers 4  # 141 s, 2,3 GB de pico
```

## La salida real

```bash
uv run python scripts/fabrica_datos.py
```

```text
━━ Fichero: 2,227,753,162 bytes · 2,717,699 cuentos · 1,362,131 bytes no ASCII (comillas curvas, acentos…)
   como texto de Python ocuparía ≥ 4.46 GB (con un solo carácter no ASCII, 2 bytes por letra) → por eso cada proceso lee su trozo del disco
━━ 32 trozos para 4 procesos (8 por proceso); cada uno acaba justo tras un <|endoftext|>:
   trozo 0: bytes 0 → 69,618,231 (69.6 MB)
   trozo 1: bytes 69,618,231 → 139,235,693 (69.6 MB)
   trozo 2: bytes 139,235,693 → 208,853,514 (69.6 MB)
   trozo 3: bytes 208,853,514 → 278,471,415 (69.6 MB)
   … alrededor del corte entre el trozo 0 y el 1: ' to explore the world again and mommy and daddy waved him goodbye.\n<|endoftext|>\nOnce upon a time, there was a little boy named Tim. Tim was three years old. One day, he saw a big '
━━ Equivalencia (fichero de validación, 5,461,747 tokens): por trozos del disco con 4 procesos = todo en memoria → True (3.5 s)
━━ Resultado: 541,622,501 tokens de entrenamiento (104 veces los 5,189,519 de antes) · 1.08 GB en uint16 · 4.113 bytes por token
   validación: 272,228 tokens, ¿idéntica byte a byte a la de siempre? True
   medido: 141 s con 4 procesos, 2.3 GB de pico (2026-12-18)
━━ Los primeros tokens: [⏎|10] [Once|427] [ upon|437] [ a|259] [ time|396] [ there|401] [ was|283] [ a|259] [ little|389] [ boy|493] [ named|402] [ Ben|552] [.|46] [ Ben|552] [ loved|501] [ to|266] [ explore|1440] [ the|262] [ world|1592] [ around|614]
━━ Vueltas al fichero que dará cada tamaño de la ley de escala (tokens ÷ 541,6 M): {'XS': 0.051, 'S': 0.126, 'M': 0.378, 'L': 0.676}
```

## Qué mirar

- **La primera versión se quedó sin memoria:** el proceso murió a los 70 s, con 9,9 GB de 15. Leía todo el fichero como texto de Python, y bastan 1,36 M bytes no ASCII para que Python guarde cada letra con 2 bytes (≥ 4,46 GB), y además estaban las copias.
- **La versión final** solo calcula en memoria dónde cortar. Cada proceso lee del disco su trozo de 69,6 MB.
- **Idéntico:**
  - leer por trozos del disco da lo mismo que codificar todo en memoria (comprobado con el fichero de validación);
  - con el fichero pequeño, el comando nuevo da exactamente los mismos `train.npy` y `val.npy` que en la fase 2.
- **El modelo L** verá el 68 % del fichero: nunca relee un cuento.

---

# Parte 2 — El código

## Dónde cortar (`story_end_offsets`)

```python
target = max(1, size // max(1, pieces))
...
file.seek(min(size, start + target))
...  # leer de 1 MB en 1 MB hasta encontrar b"<|endoftext|>"
end = position - (len(buffer) - len(block)) + found + len(marker)
```

`buffer` guarda los últimos bytes del bloque anterior, por si la marca quedó partida entre dos bloques.

## Cada proceso (`_encode_file_range`)

```python
with open(path, "rb") as file:
    file.seek(start)
    raw = file.read(end - start)
text = raw.decode("utf-8")
return np.array(_worker_tokenizer.encode(text), dtype=np.uint16)
```

## En paralelo y en orden (`encode_file_in_parallel`)

```python
with multiprocessing.get_context("spawn").Pool(workers, initializer=_load_worker_tokenizer, initargs=(tokenizer_dir,)) as pool:
    parts = pool.map(_encode_file_range, jobs, chunksize=1)   # map devuelve en el orden de jobs
return np.concatenate(parts)
```

Usamos `spawn` porque crea procesos nuevos y limpios. Con `fork`, copiar un proceso que ya tiene hilos de PyTorch puede dejarlo colgado.
