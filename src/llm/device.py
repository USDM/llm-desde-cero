"""Dónde se calcula (CPU o GPU) y con qué precisión (32 o 16 bits). Un único sitio lo decide.

Esqueleto de TK-gpu-1: se implementa en TK-gpu-2.
"""

import torch


def pick_device(name: str = "auto") -> torch.device:
    """«auto» → la GPU NVIDIA si hay, si no la CPU. «cuda» sin GPU → ValueError claro (ERR-sin-gpu)."""
    raise NotImplementedError("TK-gpu-2")


def pick_precision(name: str, device: torch.device) -> torch.dtype:
    """«auto» → bfloat16 en GPU, float32 en CPU. «bf16» en una GPU sin bf16 → ValueError claro (ERR-sin-bf16)."""
    raise NotImplementedError("TK-gpu-2")
