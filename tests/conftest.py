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
