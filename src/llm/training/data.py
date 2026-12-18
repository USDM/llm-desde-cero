"""Preparar los tokens y sacar lotes.

Preparar se hace una vez: el texto se convierte en números, se parte en entrenamiento y
validación por cuentos completos y se guarda en disco. Entrenar lee de ahí lotes al azar.
"""

import shutil
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from llm.tokenizer import Tokenizer
from llm.tokenizer.bpe import read_training_text

TRAIN_FILENAME = "train.npy"
VALIDATION_FILENAME = "val.npy"
END_OF_TEXT = "<|endoftext|>"
LARGEST_UINT16 = 65535


def split_into_stories(text: str) -> list[str]:
    """Corta el texto después de cada <|endoftext|>, conservando la marca en su cuento.

    "A<|endoftext|>B<|endoftext|>\\n" → ["A<|endoftext|>", "B<|endoftext|>", "\\n"]
    """
    pieces = text.split(END_OF_TEXT)
    stories = [piece + END_OF_TEXT for piece in pieces[:-1]]
    if pieces[-1]:
        stories.append(pieces[-1])  # lo que queda tras la última marca (p. ej. un salto de línea)
    return stories


def prepare_token_files(
    tokenizer_dir: str | Path, input_path: str | Path, output_dir: str | Path, validation_fraction: float = 0.05,
    workers: int = 1, validation_from: str | Path | None = None,
) -> tuple[int, int]:
    """Codifica el texto, lo parte por cuentos (95/5) y guarda train.npy y val.npy en uint16.

    Con `validation_from`, TODO el texto va a entrenamiento y val.npy se copia byte a byte de ese
    fichero (R-validacion-comun: la misma validación para todos los modelos). `workers` reparte el
    trabajo entre procesos por trozos de cuentos enteros: el resultado es idéntico (AC-prepare).
    Devuelve (tokens de entrenamiento, tokens de validación).
    """
    tokenizer_dir = Path(tokenizer_dir)
    if not (tokenizer_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"No hay un tokenizador en {tokenizer_dir} (falta vocab.json)")
    if validation_from is not None and not Path(validation_from).is_file():
        raise FileNotFoundError(f"No existe el fichero de validación: {validation_from}")
    tokenizer = Tokenizer.from_dir(tokenizer_dir)
    if len(tokenizer.vocab) > LARGEST_UINT16 + 1:
        raise ValueError(f"El vocabulario ({len(tokenizer.vocab)}) no cabe en 2 bytes por token")

    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if validation_from is not None:
        # Fichero grande (2,2 GB): nunca se carga entero; cada proceso lee del disco solo su trozo.
        if not input_path.is_file():
            raise FileNotFoundError(f"No existe el fichero de entrada: {input_path}")
        train_ids = encode_file_in_parallel(tokenizer_dir, input_path, workers)
        np.save(output_dir / TRAIN_FILENAME, train_ids)
        shutil.copyfile(validation_from, output_dir / VALIDATION_FILENAME)
        return len(train_ids), len(load_tokens(output_dir / VALIDATION_FILENAME))

    stories = split_into_stories(read_training_text(input_path))
    validation_stories = max(1, round(len(stories) * validation_fraction))
    # Los últimos cuentos van a validación: así ninguno queda partido entre los dos trozos.
    train_ids = encode_in_parallel(tokenizer_dir, "".join(stories[:-validation_stories]), workers)
    validation_ids = encode_in_parallel(tokenizer_dir, "".join(stories[-validation_stories:]), workers)
    np.save(output_dir / TRAIN_FILENAME, train_ids)
    np.save(output_dir / VALIDATION_FILENAME, validation_ids)
    return len(train_ids), len(validation_ids)


def split_at_story_ends(text: str, pieces: int) -> list[str]:
    """Corta el texto en ~`pieces` trozos parecidos, siempre justo después de un <|endoftext|>.

    Así ningún cuento (ni ninguna palabra) queda partido, y codificar los trozos por separado da
    exactamente lo mismo que codificar el texto entero.
    """
    target = max(1, len(text) // max(1, pieces))
    chunks, start = [], 0
    while start < len(text):
        cut = text.find(END_OF_TEXT, start + target)
        end = len(text) if cut == -1 else cut + len(END_OF_TEXT)
        chunks.append(text[start:end])
        start = end
    return chunks


_worker_tokenizer: Tokenizer | None = None


def _load_worker_tokenizer(tokenizer_dir: Path) -> None:
    global _worker_tokenizer
    _worker_tokenizer = Tokenizer.from_dir(tokenizer_dir)


def _encode_chunk(chunk: str) -> np.ndarray:
    return np.array(_worker_tokenizer.encode(chunk), dtype=np.uint16)  # uint16 ya en el trabajador: ocupa 14 veces menos


def story_end_offsets(path: Path, pieces: int) -> list[tuple[int, int]]:
    """Trozos (inicio, fin) en bytes de ~tamaño/pieces, cortando justo después de un <|endoftext|>."""
    size, marker = path.stat().st_size, END_OF_TEXT.encode("utf-8")
    target = max(1, size // max(1, pieces))
    ranges, start = [], 0
    with open(path, "rb") as file:
        while start < size:
            file.seek(min(size, start + target))
            position, buffer = file.tell(), b""
            while True:  # leer de 1 MB en 1 MB hasta encontrar la marca (o el final)
                block = file.read(1 << 20)
                if not block:
                    end = size
                    break
                buffer = buffer[-len(marker):] + block
                found = buffer.find(marker)
                if found != -1:
                    end = position - (len(buffer) - len(block)) + found + len(marker)
                    break
                position += len(block)
            ranges.append((start, end))
            start = end
    return ranges


def _encode_file_range(job: tuple[str, int, int]) -> np.ndarray:
    path, start, end = job
    with open(path, "rb") as file:
        file.seek(start)
        raw = file.read(end - start)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} no es texto UTF-8 válido (cerca del byte {start + error.start})") from error
    return _encode_chunk(text)


def encode_file_in_parallel(tokenizer_dir: Path, path: Path, workers: int) -> np.ndarray:
    """Como encode_in_parallel, pero leyendo cada trozo del disco: la memoria no depende del tamaño del fichero."""
    jobs = [(str(path), start, end) for start, end in story_end_offsets(path, workers * 8)]
    if workers <= 1:
        _load_worker_tokenizer(tokenizer_dir)
        parts = [_encode_file_range(job) for job in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers, initializer=_load_worker_tokenizer, initargs=(tokenizer_dir,)) as pool:
            parts = pool.map(_encode_file_range, jobs, chunksize=1)
    return np.concatenate(parts) if parts else np.array([], dtype=np.uint16)


def encode_in_parallel(tokenizer_dir: Path, text: str, workers: int) -> np.ndarray:
    """Codifica `text` con `workers` procesos, en trozos de cuentos enteros, y junta los resultados en orden."""
    chunks = split_at_story_ends(text, workers * 8)  # 8 trozos por trabajador: se reparten mejor
    if workers <= 1:
        _load_worker_tokenizer(tokenizer_dir)
        parts = [_encode_chunk(chunk) for chunk in chunks]
    else:
        # «spawn»: procesos nuevos y limpios (copiar uno con hilos de PyTorch con «fork» puede colgarse).
        with multiprocessing.get_context("spawn").Pool(workers, initializer=_load_worker_tokenizer, initargs=(tokenizer_dir,)) as pool:
            parts = pool.map(_encode_chunk, chunks)  # map conserva el orden
    return np.concatenate(parts) if parts else np.array([], dtype=np.uint16)


def load_tokens(path: str | Path) -> np.ndarray:
    """Abre un .npy de tokens sin cargarlo entero en memoria (memmap)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el fichero de tokens: {path}")
    return np.load(path, mmap_mode="r")


def get_batch(
    tokens: np.ndarray, batch_size: int, context_length: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trozos al azar: entradas (lote, posiciones) y objetivos = las mismas desplazadas una posición."""
    if len(tokens) <= context_length:
        raise ValueError(f"Hay {len(tokens)} tokens y hacen falta más de {context_length} para sacar un lote")
    # Dónde empieza cada trozo; el generador propio hace que retomar dé los mismos lotes.
    starts = torch.randint(0, len(tokens) - context_length, (batch_size,), generator=generator).numpy()
    window = starts[:, None] + np.arange(context_length + 1)  # (lote, posiciones + 1)
    chunks = torch.from_numpy(tokens[window].astype(np.int64))
    return chunks[:, :-1], chunks[:, 1:]  # el objetivo de cada posición es el token siguiente
