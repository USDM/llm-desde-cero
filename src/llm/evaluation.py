"""Evaluar un modelo con números: perplejidad y un examen de completar la palabra.

Misma regla que el modelo: sin piezas hechas de PyTorch (lo vigila tests/test_sin_atajos.py).
"""

import math

import numpy as np
import torch
from torch import nn

from llm.device import model_device
from llm.tokenizer import Tokenizer
from llm.training.loss import cross_entropy

NUMBER_OF_WINDOWS = 512
EXAM_QUESTIONS = 100
EXAM_CONTEXT_TOKENS = 32
EXAM_SEED = 2026
END_OF_TEXT = b"<|endoftext|>"
MINIMUM_WORD_LETTERS = 3


@torch.no_grad()
def perplexity(
    model: nn.Module, tokens: np.ndarray, number_of_windows: int = NUMBER_OF_WINDOWS, batch_size: int = 32, window: int | None = None,
) -> tuple[float, float]:
    """Pérdida media y perplejidad (= e^pérdida) en ventanas sin solaparse. Devuelve (pérdida, perplejidad).

    Las ventanas son siempre las primeras (0–128, 128–256…): así dos checkpoints se miden con
    exactamente las mismas predicciones y sus números se pueden comparar. `window` (≤ contexto del
    modelo) permite medir modelos de contexto distinto con ventanas iguales (R-comparar-128).
    """
    context_length = window or model.context_length
    if context_length > model.context_length:
        raise ValueError(f"La ventana ({context_length}) no cabe en el contexto del modelo ({model.context_length})")
    device = model_device(model)
    available_windows = (len(tokens) - 1) // context_length  # cada ventana necesita 1 token más (el objetivo del último)
    windows = min(number_of_windows, available_windows)
    total_loss, total_predictions = 0.0, 0
    for first_window in range(0, windows, batch_size):
        starts = np.arange(first_window, min(first_window + batch_size, windows)) * context_length
        chunks = torch.from_numpy(tokens[starts[:, None] + np.arange(context_length + 1)].astype(np.int64))
        chunks = chunks.to(device)
        inputs, targets = chunks[:, :-1], chunks[:, 1:]
        predictions = targets.numel()
        total_loss += cross_entropy(model(inputs), targets).item() * predictions  # la media del lote × cuántas hay
        total_predictions += predictions
    mean_loss = total_loss / total_predictions
    return mean_loss, math.exp(mean_loss)


def whole_word_ids(tokenizer: Tokenizer) -> np.ndarray:
    """Los tokens que son una palabra entera: espacio delante, solo letras, al menos 3 letras («␣girl»)."""
    ids = []
    for token_id, piece in tokenizer.vocab.items():
        text = piece.decode("utf-8", errors="replace")
        if text.startswith(" ") and text[1:].isalpha() and len(text) - 1 >= MINIMUM_WORD_LETTERS:
            ids.append(token_id)
    return np.array(sorted(ids))


def build_cloze_exam(
    tokens: np.ndarray, tokenizer: Tokenizer, number_of_questions: int = EXAM_QUESTIONS,
    context_tokens: int = EXAM_CONTEXT_TOKENS, seed: int = EXAM_SEED,
) -> list[dict]:
    """Preguntas {"context": [ids], "answer": id}: contexto del mismo cuento y una palabra entera tapada."""
    tokens = np.asarray(tokens)
    end_of_text_id = tokenizer.id_by_piece[END_OF_TEXT]
    # Candidatas: posiciones con una palabra entera y al menos `context_tokens` tokens delante.
    positions = np.nonzero(np.isin(tokens, whole_word_ids(tokenizer)))[0]
    positions = positions[positions >= context_tokens]
    # Que en el contexto no haya un fin de cuento: así todo el contexto es del mismo cuento.
    end_of_text_so_far = np.concatenate([[0], np.cumsum(tokens == end_of_text_id)])
    same_story = end_of_text_so_far[positions] - end_of_text_so_far[positions - context_tokens] == 0
    positions = positions[same_story]
    if len(positions) < number_of_questions:
        raise ValueError(f"Solo hay {len(positions)} preguntas posibles y se piden {number_of_questions}")
    chosen = np.sort(np.random.default_rng(seed).choice(positions, size=number_of_questions, replace=False))
    return [{"context": tokens[p - context_tokens:p].astype(int).tolist(), "answer": int(tokens[p])} for p in chosen]


@torch.no_grad()
def score_cloze_exam(model: nn.Module, exam: list[dict]) -> dict:
    """{"top1": fracción de aciertos en primera opción, "top5": fracción entre las 5 favoritas}."""
    device = model_device(model)
    contexts = torch.tensor([question["context"] for question in exam], device=device)
    answers = torch.tensor([question["answer"] for question in exam], device=device)
    last_scores = model(contexts)[:, -1]  # (preguntas, vocab): la apuesta tras el contexto
    best_five = last_scores.topk(5, dim=-1).indices  # (preguntas, 5)
    top1 = (best_five[:, 0] == answers).float().mean().item()
    top5 = (best_five == answers[:, None]).any(dim=-1).float().mean().item()
    return {"top1": top1, "top5": top5}
