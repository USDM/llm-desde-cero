"""Dónde se calcula (CPU o GPU) y con qué precisión (32 o 16 bits). Un único sitio lo decide.

La GPU no cambia ninguna fórmula: solo dónde viven los números (`.to(device)`) y con qué precisión
se hacen las multiplicaciones grandes (`torch.autocast` en bfloat16).
"""

import contextlib

import torch
from torch import nn

PRECISIONS = {"fp32": torch.float32, "bf16": torch.bfloat16}


def pick_device(name: str = "auto") -> torch.device:
    """«auto» → la GPU NVIDIA si hay, si no la CPU. «cuda» sin GPU → ValueError claro (ERR-sin-gpu)."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name not in ("cpu", "cuda"):
        raise ValueError(f"Dispositivo desconocido: {name!r} (usa auto, cpu o cuda)")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("No hay ninguna GPU NVIDIA visible (torch.cuda.is_available() es False): usa --device cpu")
    return torch.device(name)


def pick_precision(name: str, device: torch.device) -> torch.dtype:
    """«auto» → bfloat16 en una GPU que lo soporte, float32 en CPU. bf16 sin soporte → ValueError (ERR-sin-bf16)."""
    if name == "auto":
        name = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    if name not in PRECISIONS:
        raise ValueError(f"Precisión desconocida: {name!r} (usa auto, fp32 o bf16)")
    if name == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Esta GPU no soporta bfloat16: usa --precision fp32")
    return PRECISIONS[name]


def model_device(model: nn.Module) -> torch.device:
    """Dónde están los pesos del modelo (ahí hay que mandar los datos). Sin pesos (modelos de prueba), la CPU."""
    first_parameter = next(model.parameters(), None)
    return first_parameter.device if first_parameter is not None else torch.device("cpu")


def autocast(device: torch.device, precision: torch.dtype):
    """Dentro, las multiplicaciones de matrices van en `precision`; con float32 no cambia nada."""
    if precision == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=precision)
