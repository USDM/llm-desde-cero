"""La fábrica de TK-gpu-3: todos los cuentos de TinyStories, listos para entrenar.

Lee los ficheros ya preparados (data/tinystories-full, hecho con `llm.data prepare
--validation-from … --workers 4`) y comprueba lo que promete el PR. `compute()` lo usa
scripts/visual_datos.py.

Uso:  uv run python scripts/fabrica_datos.py
"""

import sys
import time
from pathlib import Path

import numpy as np

from llm.tokenizer import Tokenizer
from llm.training.data import END_OF_TEXT, encode_file_in_parallel, load_tokens, story_end_offsets

ROOT = Path(__file__).parent.parent
TRAIN_TEXT = ROOT / "data" / "TinyStoriesV2-GPT4-train.txt"
VALID_TEXT = ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt"
FULL, SMALL = ROOT / "data" / "tinystories-full", ROOT / "data" / "tinystories-valid"
TOKENIZER = ROOT / "tokenizers" / "tinystories-10k"
MEASURED = {"segundos": 141, "procesos": 4, "memoria_gb": 2.3, "fecha": "2026-12-18"}  # medido con /usr/bin/time al preparar
SIZES_TOKENS = {"XS": 27_736_320, "S": 68_262_400, "M": 204_702_720, "L": 366_036_480}  # 20 × parámetros (fábrica de TK-gpu-1)


def count_markers(path: Path) -> tuple[int, int]:
    """Cuántos <|endoftext|> hay y cuántos bytes no son ASCII, leyendo de 64 MB en 64 MB."""
    marker, stories, non_ascii, tail = END_OF_TEXT.encode(), 0, 0, b""
    with open(path, "rb") as file:
        while block := file.read(64 << 20):
            data = tail + block
            stories += data.count(marker) - tail.count(marker)
            non_ascii += int(np.count_nonzero(np.frombuffer(block, dtype=np.uint8) > 127))
            tail = data[-(len(marker) - 1):]
    return stories, non_ascii


def compute() -> dict:
    tokenizer = Tokenizer.from_dir(TOKENIZER)
    train, validation = load_tokens(FULL / "train.npy"), load_tokens(FULL / "val.npy")
    stories, non_ascii = count_markers(TRAIN_TEXT)
    ranges = story_end_offsets(TRAIN_TEXT, MEASURED["procesos"] * 8)
    with open(TRAIN_TEXT, "rb") as file:
        file.seek(ranges[1][0] - 300)
        around_cut = file.read(400).decode("utf-8", errors="replace")
    started = time.perf_counter()
    streamed = encode_file_in_parallel(TOKENIZER, VALID_TEXT, 4)
    seconds_small = time.perf_counter() - started
    in_memory = np.array(tokenizer.encode(VALID_TEXT.read_text(encoding="utf-8")), dtype=np.uint16)
    first = train[:40].astype(int).tolist()
    return {
        "palabras": ["x"],
        "bytes": TRAIN_TEXT.stat().st_size, "bytes_valid": VALID_TEXT.stat().st_size, "cuentos": stories, "no_ascii": non_ascii,
        "tokens": len(train), "tokens_val": len(validation), "tokens_antes": len(load_tokens(SMALL / "train.npy")),
        "npy_bytes": (FULL / "train.npy").stat().st_size, "bytes_por_token": round(TRAIN_TEXT.stat().st_size / len(train), 3),
        "val_identica": (FULL / "val.npy").read_bytes() == (SMALL / "val.npy").read_bytes(),
        "trozos": [[a, b] for a, b in ranges], "corte": around_cut, "medido": MEASURED,
        "equivalencia": {"identico": bool(np.array_equal(streamed, in_memory)), "tokens": len(in_memory), "segundos": round(seconds_small, 1)},
        "primeros": [[tokenizer.vocab[i].decode("utf-8", errors="replace"), i] for i in first],
        "vueltas": {name: round(tokens / len(train), 3) for name, tokens in SIZES_TOKENS.items()},
        "str_gb_ascii": round(TRAIN_TEXT.stat().st_size / 1e9, 2),
        "str_gb_unicode": round(TRAIN_TEXT.stat().st_size * 2 / 1e9, 2),
    }


if __name__ == "__main__":
    d = compute()
    print(f"━━ Fichero: {d['bytes']:,} bytes · {d['cuentos']:,} cuentos · {d['no_ascii']:,} bytes no ASCII (comillas curvas, acentos…)")
    print(f"   como texto de Python ocuparía ≥ {d['str_gb_unicode']} GB (con un solo carácter no ASCII, 2 bytes por letra) → por eso cada proceso lee su trozo del disco")
    print(f"━━ {len(d['trozos'])} trozos para {d['medido']['procesos']} procesos (8 por proceso); cada uno acaba justo tras un <|endoftext|>:")
    for i, (a, b) in enumerate(d["trozos"][:4]):
        print(f"   trozo {i}: bytes {a:,} → {b:,} ({(b - a) / 1e6:.1f} MB)")
    print(f"   … alrededor del corte entre el trozo 0 y el 1: {d['corte'][-180:]!r}")
    e = d["equivalencia"]
    print(f"━━ Equivalencia (fichero de validación, {e['tokens']:,} tokens): por trozos del disco con 4 procesos = todo en memoria → {e['identico']} ({e['segundos']} s)")
    print(f"━━ Resultado: {d['tokens']:,} tokens de entrenamiento ({d['tokens'] / d['tokens_antes']:.0f} veces los {d['tokens_antes']:,} de antes) · "
          f"{d['npy_bytes'] / 1e9:.2f} GB en uint16 · {d['bytes_por_token']} bytes por token")
    print(f"   validación: {d['tokens_val']:,} tokens, ¿idéntica byte a byte a la de siempre? {d['val_identica']}")
    print(f"   medido: {d['medido']['segundos']} s con {d['medido']['procesos']} procesos, {d['medido']['memoria_gb']} GB de pico ({d['medido']['fecha']})")
    print("━━ Los primeros tokens:", " ".join(f"[{t}|{i}]" for t, i in d["primeros"][:20]).replace("\n", "⏎"))
    print("━━ Vueltas al fichero que dará cada tamaño de la ley de escala (tokens ÷ 541,6 M):", d["vueltas"])
