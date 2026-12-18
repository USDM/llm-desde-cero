"""La pérdida: un número que dice cuánto se equivoca el modelo."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Media de −log(probabilidad del token correcto), en nats.

    logits (..., vocab) · targets (...) enteros → escalar

    En vez de calcular softmax y luego el logaritmo (que con números grandes desborda o pierde
    precisión), se usa directamente:
        −log(e^correcto / Σ e^todos) = log(Σ e^todos) − correcto
    y log(Σ e^todos) se calcula restando antes el máximo («logsumexp»).
    """
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)  # (todas las posiciones, vocab)
    flat_targets = targets.reshape(-1)  # (todas las posiciones,)

    largest = flat_logits.max(dim=-1, keepdim=True).values
    log_sum_exp = largest.squeeze(-1) + torch.log(torch.exp(flat_logits - largest).sum(dim=-1))
    # La puntuación que el modelo dio a la palabra correcta en cada posición.
    correct_logit = flat_logits.gather(dim=-1, index=flat_targets.unsqueeze(-1)).squeeze(-1)
    return (log_sum_exp - correct_logit).mean()
