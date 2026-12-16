from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

# Tests escritos antes que el código (TK-tokenizador-bpe-1). Cada marca se quita en el
# PR que implementa lo que el test comprueba. Es estricta: si el test empieza a pasar
# sin quitar la marca, la suite falla. Y solo acepta NotImplementedError como fallo
# «esperado»: cualquier otro error sale como fallo de verdad.
pendiente_tk2 = pytest.mark.xfail(
    strict=True, raises=NotImplementedError, reason="Se implementa en TK-tokenizador-bpe-2"
)
pendiente_tk3 = pytest.mark.xfail(
    strict=True, raises=NotImplementedError, reason="Se implementa en TK-tokenizador-bpe-3"
)


@pytest.fixture
def corpus_pequeno() -> Path:
    return FIXTURES / "corpus_pequeno.txt"


@pytest.fixture
def gpt2_dir() -> Path:
    """Vocabulario y fusiones oficiales de GPT-2 (licencia MIT), descargados de Hugging Face."""
    return FIXTURES / "gpt2"
