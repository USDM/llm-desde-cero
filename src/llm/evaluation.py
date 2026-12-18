"""Evaluar un modelo con números: perplejidad y un examen de completar la palabra. Pendiente de TK-inferencia-4.

Misma regla que el modelo: sin piezas hechas de PyTorch (lo vigila tests/test_sin_atajos.py).
"""

import numpy as np
import torch
from torch import nn

from llm.tokenizer import Tokenizer

NUMBER_OF_WINDOWS = 512
EXAM_QUESTIONS = 100
EXAM_CONTEXT_TOKENS = 32
EXAM_SEED = 2026


def perplexity(model: nn.Module, tokens: np.ndarray, number_of_windows: int = NUMBER_OF_WINDOWS, batch_size: int = 32) -> tuple[float, float]:
    """Pérdida media y perplejidad (= e^pérdida) en ventanas de contexto sin solaparse. Devuelve (pérdida, perplejidad)."""
    raise NotImplementedError("TK-inferencia-4")


def build_cloze_exam(
    tokens: np.ndarray, tokenizer: Tokenizer, number_of_questions: int = EXAM_QUESTIONS,
    context_tokens: int = EXAM_CONTEXT_TOKENS, seed: int = EXAM_SEED,
) -> list[dict]:
    """Preguntas {"context": [ids], "answer": id}: contexto del mismo cuento y una palabra entera tapada."""
    raise NotImplementedError("TK-inferencia-4")


def score_cloze_exam(model: nn.Module, exam: list[dict]) -> dict:
    """{"top1": fracción de aciertos en primera opción, "top5": fracción entre las 5 favoritas}."""
    raise NotImplementedError("TK-inferencia-4")
