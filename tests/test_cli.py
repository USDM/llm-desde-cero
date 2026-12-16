"""Promesas de los comandos train / encode / decode (TK-tokenizador-bpe-3)."""

import subprocess
import sys

import pytest

from conftest import FIXTURES


def ejecutar(*argumentos: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "llm.tokenizer", *argumentos],
        capture_output=True,
        text=True,
    )


# Los comandos todavía no existen: el subproceso no lanza NotImplementedError hacia
# aquí, así que estos tests se marcan con un xfail estricto sin `raises`.
pendiente_cli = pytest.mark.xfail(strict=True, reason="Se implementa en TK-tokenizador-bpe-3")


@pendiente_cli
def test_train_encode_decode(tmp_path):
    """BEH-train, BEH-encode, BEH-decode."""
    salida = tmp_path / "tok"
    entrenar = ejecutar(
        "train", "--input", str(FIXTURES / "corpus_pequeno.txt"),
        "--vocab-size", "400", "--out", str(salida),
    )
    assert entrenar.returncode == 0, entrenar.stderr
    assert (salida / "vocab.json").exists()

    codificar = ejecutar("encode", "--tokenizer", str(salida), "Once upon a time")
    assert codificar.returncode == 0, codificar.stderr
    ids = codificar.stdout.splitlines()[0].split()

    decodificar = ejecutar("decode", "--tokenizer", str(salida), *ids)
    assert decodificar.returncode == 0, decodificar.stderr
    assert decodificar.stdout.rstrip("\n") == "Once upon a time"


@pendiente_cli
def test_vocab_demasiado_pequeno_sale_con_error(tmp_path):
    """ERR-vocab-pequeno desde el comando: mensaje claro y código ≠ 0."""
    resultado = ejecutar(
        "train", "--input", str(FIXTURES / "corpus_pequeno.txt"),
        "--vocab-size", "100", "--out", str(tmp_path / "tok"),
    )
    assert resultado.returncode != 0
    assert "vocab_size" in resultado.stderr
    assert "Traceback" not in resultado.stderr
