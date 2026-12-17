"""Promesas del entrenamiento BPE (TK-tokenizador-bpe-2).

Cada test cita el criterio o la regla de la especificación que comprueba
(specs/FEAT-tokenizador-bpe/02b-module-v1.md).
"""

import pytest

from conftest import pendiente_tk2
from llm.tokenizer.bpe import (
    build_vocab,
    count_word_frequencies,
    learn_merges,
    learn_merges_naive,
    pretokenize,
    split_on_special_tokens,
    train_bpe,
)


def palabra(texto: str) -> tuple[bytes, ...]:
    """'low' → (b'l', b'o', b'w'): una palabra partida en bytes sueltos."""
    return tuple(bytes([byte]) for byte in texto.encode("utf-8"))


# El ejemplo a mano de la clase: low×5 lower×2 newest×6 widest×3.
EJEMPLO_A_MANO = {
    palabra("low"): 5,
    palabra("lower"): 2,
    palabra("newest"): 6,
    palabra("widest"): 3,
}


@pendiente_tk2
def test_ejemplo_a_mano_da_las_fusiones_esperadas():
    """AC-ejemplo-mano. «e s» y «s t» empatan a 9; gana el mayor por orden de bytes: s+t."""
    assert learn_merges(EJEMPLO_A_MANO, 4) == [
        (b"s", b"t"),
        (b"e", b"st"),
        (b"o", b"w"),
        (b"l", b"ow"),
    ]


@pendiente_tk2
def test_version_incremental_igual_a_la_de_libro(corpus_pequeno):
    """AC-incremental-igual: la versión rápida no cambia el resultado."""
    texto = corpus_pequeno.read_text(encoding="utf-8")
    frecuencias = count_word_frequencies(texto, ["<|endoftext|>"])
    assert learn_merges(frecuencias, 300) == learn_merges_naive(frecuencias, 300)


@pendiente_tk2
def test_pretokenize_corta_como_gpt2():
    """R-pretok: el espacio va pegado al principio de la palabra siguiente."""
    assert pretokenize("Hello, world! It's 2024.") == [
        "Hello", ",", " world", "!", " It", "'s", " 2024", ".",
    ]


@pendiente_tk2
def test_especiales_separan_y_gana_el_mas_largo():
    """R-special."""
    assert split_on_special_tokens("hola<|endoftext|>adiós", ["<|endoftext|>"]) == [
        "hola", "<|endoftext|>", "adiós",
    ]
    assert split_on_special_tokens("a<|x|><|x|>b", ["<|x|>", "<|x|><|x|>"]) == [
        "a", "<|x|><|x|>", "b",
    ]


@pendiente_tk2
def test_especiales_no_se_cuentan_como_palabras():
    """R-special: «<|endoftext|>» nunca entra en el conteo, así que nunca se fusiona."""
    frecuencias = count_word_frequencies("cat<|endoftext|>cat", ["<|endoftext|>"])
    assert frecuencias == {palabra("cat"): 2}


@pendiente_tk2
def test_orden_del_vocabulario():
    """R-bytes: 0–255 bytes, luego especiales, luego una entrada por fusión."""
    vocab = build_vocab(["<|endoftext|>"], [(b"s", b"t"), (b"e", b"st")])
    assert vocab[0] == b"\x00" and vocab[255] == b"\xff"
    assert vocab[256] == b"<|endoftext|>"
    assert vocab[257] == b"st"
    assert vocab[258] == b"est"
    assert len(vocab) == 259


@pendiente_tk2
def test_train_bpe_respeta_vocab_size(corpus_pequeno):
    """R-vocab-size: vocab_size cuenta bytes + especiales + fusiones."""
    vocab, merges = train_bpe(corpus_pequeno, vocab_size=300)
    assert len(vocab) == 300
    assert len(merges) == 300 - 256 - 1
    primera_izquierda, primera_derecha = merges[0]
    assert vocab[257] == primera_izquierda + primera_derecha


@pendiente_tk2
def test_vocab_demasiado_pequeno_da_error(corpus_pequeno):
    """ERR-vocab-pequeno."""
    with pytest.raises(ValueError, match="vocab_size"):
        train_bpe(corpus_pequeno, vocab_size=200)


@pendiente_tk2
def test_fichero_inexistente_da_error(tmp_path):
    """ERR-fichero."""
    ruta = tmp_path / "no-existe.txt"
    with pytest.raises(FileNotFoundError, match="no-existe.txt"):
        train_bpe(ruta, vocab_size=300)


@pendiente_tk2
def test_fichero_no_utf8_da_error(tmp_path):
    """ERR-fichero."""
    ruta = tmp_path / "latin1.txt"
    ruta.write_bytes("canción".encode("latin-1"))
    with pytest.raises(ValueError, match="latin1.txt"):
        train_bpe(ruta, vocab_size=300)
