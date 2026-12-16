"""Promesas de codificar, decodificar, guardar y cargar (TK-tokenizador-bpe-3)."""

import pytest

from conftest import FIXTURES, pendiente_tk3
from llm.tokenizer import Tokenizer
from llm.tokenizer.bpe import train_bpe

FRASES_IDA_Y_VUELTA = [
    "Once upon a time, there was a little cat.",
    "Canción, niño, pingüino: tildes, ñ y diéresis.",
    "Emojis 🐈‍⬛🚀 y símbolos ∑ ≤ π",
    "Saltos\nde línea\r\ny\ttabuladores",
    "Espacios    repetidos   ",
    "",
    "Fin del cuento.<|endoftext|>Otro cuento empieza.",
]


def tokenizer_pequeno() -> Tokenizer:
    """Pendiente de TK-2 y TK-3: se construye dentro de cada test, no como fixture,
    para que el NotImplementedError caiga dentro del test y cuente como xfail."""
    vocab, merges = train_bpe(FIXTURES / "corpus_pequeno.txt", vocab_size=400)
    return Tokenizer(vocab, merges)


@pendiente_tk3
@pytest.mark.parametrize("frase", FRASES_IDA_Y_VUELTA)
def test_ida_y_vuelta(frase):
    """AC-roundtrip / R-roundtrip."""
    tokenizer = tokenizer_pequeno()
    assert tokenizer.decode(tokenizer.encode(frase)) == frase


@pendiente_tk3
def test_endoftext_es_un_unico_id_y_no_se_pega():
    """AC-especiales."""
    tokenizer = tokenizer_pequeno()
    id_especial = 256
    ids = tokenizer.encode("cat.<|endoftext|>The")
    assert ids.count(id_especial) == 1
    posicion = ids.index(id_especial)
    assert tokenizer.decode(ids[:posicion]) == "cat."
    assert tokenizer.decode(ids[posicion + 1 :]) == "The"


@pendiente_tk3
def test_bytes_invalidos_se_decodifican_como_reemplazo():
    """R-decode-invalido: el byte 0xFF solo no es UTF-8 válido."""
    assert tokenizer_pequeno().decode([0xFF]) == "�"


@pendiente_tk3
def test_id_desconocido_da_error():
    """ERR-id-desconocido."""
    with pytest.raises(ValueError, match="999999"):
        tokenizer_pequeno().decode([999999])


@pendiente_tk3
def test_guardar_y_cargar_no_cambia_nada(tmp_path):
    """AC-guardar-cargar."""
    tokenizer = tokenizer_pequeno()
    tokenizer.save(tmp_path)
    assert (tmp_path / "vocab.json").exists() and (tmp_path / "merges.txt").exists()
    cargado = Tokenizer.from_dir(tmp_path)
    for frase in FRASES_IDA_Y_VUELTA:
        assert cargado.encode(frase) == tokenizer.encode(frase)


@pendiente_tk3
def test_igual_que_gpt2(gpt2_dir):
    """AC-gpt2: con el vocabulario oficial de GPT-2 damos los mismos ids que tiktoken."""
    tiktoken = pytest.importorskip("tiktoken")
    try:
        referencia = tiktoken.get_encoding("gpt2")
    except Exception as error:  # sin red la primera vez
        pytest.skip(f"tiktoken no pudo cargar gpt2: {error}")
    nuestro = Tokenizer.from_dir(gpt2_dir)
    for frase in FRASES_IDA_Y_VUELTA:
        assert nuestro.encode(frase) == referencia.encode(frase, allowed_special="all")
