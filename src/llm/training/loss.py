"""Pendiente de TK-transformer-5."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Media de −log(probabilidad del token correcto), en nats.

    logits (..., vocab) · targets (...) enteros → escalar
    """
    raise NotImplementedError("TK-transformer-5")
