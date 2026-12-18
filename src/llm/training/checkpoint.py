"""Guardar y retomar un entrenamiento."""

from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch
from torch import nn

from llm.training.optimizer import AdamW


def save_checkpoint(
    path: str | Path, model: nn.Module, optimizer: AdamW, step: int, generator: torch.Generator
) -> None:
    """Guarda todo lo necesario para seguir exactamente donde se quedó."""
    config = getattr(model, "config", None)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),  # sin su historial, retomar daría otro resultado
        "step": step,
        "generator": generator.get_state(),  # el azar que elige los lotes
        "config": asdict(config) if is_dataclass(config) else None,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def read_checkpoint(path: str | Path, device: torch.device | str | None = "cpu") -> dict:
    """Lee un checkpoint y pone sus tensores en `device` (por defecto la CPU): así uno hecho en la GPU se usa en casa."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {path}")
    # weights_only=True: cargar un checkpoint nunca ejecuta código.
    return torch.load(path, weights_only=True, map_location=device)


def load_checkpoint(path: str | Path, model: nn.Module, optimizer: AdamW, generator: torch.Generator) -> int:
    """Restaura pesos, optimizador y generador. Devuelve el paso guardado."""
    checkpoint = read_checkpoint(path)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    generator.set_state(checkpoint["generator"])
    return checkpoint["step"]
