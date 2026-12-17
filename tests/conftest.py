from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

@pytest.fixture
def corpus_pequeno() -> Path:
    return FIXTURES / "corpus_pequeno.txt"


@pytest.fixture
def gpt2_dir() -> Path:
    """Vocabulario y fusiones oficiales de GPT-2 (licencia MIT), descargados de Hugging Face."""
    return FIXTURES / "gpt2"


# --- FEAT-transformer: promesas escritas antes que el código (TK-transformer-1) ---------
# Estrictas: si un test empieza a pasar sin quitar la marca, la suite falla. Solo aceptan
# NotImplementedError como fallo «esperado»; cualquier otro error sale en rojo.
def pendiente(ticket: int) -> pytest.MarkDecorator:
    return pytest.mark.xfail(
        strict=True, raises=NotImplementedError, reason=f"Se implementa en TK-transformer-{ticket}"
    )


def pendiente_comando(ticket: int) -> pytest.MarkDecorator:
    """Para comandos ejecutados en otro proceso: allí el NotImplementedError no llega aquí."""
    return pytest.mark.xfail(strict=True, reason=f"Se implementa en TK-transformer-{ticket}")


def tiny_model_config():
    """Un modelo minúsculo para tests rápidos (vocabulario 300, como el tokenizador de prueba)."""
    from llm.model.transformer import ModelConfig

    return ModelConfig(vocab_size=300, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64)
