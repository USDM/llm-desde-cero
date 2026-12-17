# Parada completa — Tokenizador BPE (antes del merge de TK-tokenizador-bpe-3)

Objetivo: comprobar con tus propias manos que el tokenizador cumple la necesidad
(`specs/FEAT-tokenizador-bpe/01-need-v1.md`).

## 1. Entrenar (≤ 5 min, ≤ 4 GB)

```bash
cd ~/projects/llm-desde-cero
git checkout feat/tokenizador-bpe-3-tokenizer && uv sync
./scripts/descargar_tinystories.sh
uv run python -m llm.tokenizer train --input data/TinyStoriesV2-GPT4-valid.txt \
    --vocab-size 10000 --out tokenizers/tinystories-10k
```

Qué deberías ver: el avance cada 1000 fusiones y, al final, «Vocabulario de 10000 piezas… (~16 s)».

## 2. Tus frases

```bash
uv run python -m llm.tokenizer encode --tokenizer tokenizers/tinystories-10k "Once upon a time"
uv run python -m llm.tokenizer encode --tokenizer tokenizers/tinystories-10k "Canción con ñ y 🐈"
uv run python -m llm.tokenizer decode --tokenizer tokenizers/tinystories-10k <los números>
```

- [ ] « the», « Once» y « upon» salen como **una** pieza cada una.
- [ ] Una palabra rara (por ejemplo `hepatotoxicity`) sale en varias piezas.
- [ ] `decode` con esos números devuelve tu frase **idéntica**, también con tildes y emojis.

## 3. La fábrica

```bash
uv run python scripts/fabrica_tokenizer.py "tu frase"
```

- [ ] Puedes explicar con tus palabras por qué una palabra frecuente queda en un solo token y
      una rara en varios (es el criterio de éxito de la necesidad).

## 4. Mirar los ficheros

Abre `tokenizers/tinystories-10k/merges.txt` y `vocab.json`. Las primeras fusiones son las
combinaciones más comunes del inglés, y `Ġ` es el espacio.
