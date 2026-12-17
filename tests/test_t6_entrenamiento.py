"""Promesas de datos, checkpoints y bucle (TK-transformer-6). Spec: BEH-prepare, D-split, AC-retomar, ERR-datos."""

import subprocess
import sys

import numpy as np
import torch

from conftest import FIXTURES, pendiente, pendiente_comando, tiny_model_config
from llm.model.transformer import TransformerLM
from llm.tokenizer import Tokenizer, train_bpe
from llm.training.checkpoint import load_checkpoint, save_checkpoint
from llm.training.data import get_batch, load_tokens, prepare_token_files
from llm.training.loop import TrainingSettings, train_one_step
from llm.training.optimizer import AdamW


def small_tokenizer_dir(tmp_path):
    vocab, merges = train_bpe(FIXTURES / "corpus_pequeno.txt", vocab_size=300)
    Tokenizer(vocab, merges).save(tmp_path / "tok")
    return tmp_path / "tok"


@pendiente(6)
def test_prepare_parte_por_cuentos_y_guarda_uint16(tmp_path):
    tokenizer_dir = small_tokenizer_dir(tmp_path)
    train_count, validation_count = prepare_token_files(
        tokenizer_dir, FIXTURES / "corpus_pequeno.txt", tmp_path / "datos", validation_fraction=0.25
    )
    train_tokens = load_tokens(tmp_path / "datos" / "train.npy")
    validation_tokens = load_tokens(tmp_path / "datos" / "val.npy")
    assert train_tokens.dtype == np.uint16 and validation_tokens.dtype == np.uint16
    assert (len(train_tokens), len(validation_tokens)) == (train_count, validation_count)
    end_of_text_id = 256
    assert train_tokens[-1] == end_of_text_id  # el entrenamiento acaba al final de un cuento
    tokenizer = Tokenizer.from_dir(tokenizer_dir)
    full_text = (FIXTURES / "corpus_pequeno.txt").read_text(encoding="utf-8")
    assert train_count + validation_count == len(tokenizer.encode(full_text))


@pendiente(6)
def test_get_batch_da_objetivos_desplazados_una_posicion():
    tokens = np.arange(100, dtype=np.uint16)
    inputs, targets = get_batch(tokens, batch_size=4, context_length=8, generator=torch.Generator().manual_seed(0))
    assert inputs.shape == targets.shape == (4, 8)
    assert inputs.dtype == torch.long
    assert torch.equal(targets, inputs + 1)


@pendiente(6)
def test_retomar_da_exactamente_lo_mismo_que_no_parar(tmp_path):
    """AC-retomar: 10 pasos seguidos = 5 + guardar + cargar + 5."""
    config = tiny_model_config()
    tokens = np.random.default_rng(0).integers(0, config.vocab_size, 5000).astype(np.uint16)
    settings = TrainingSettings(batch_size=4, warmup_steps=2, total_steps=10)

    def fresh_run():
        torch.manual_seed(0)
        model = TransformerLM(config)
        optimizer = AdamW(model.parameters(), learning_rate=settings.max_learning_rate,
                          betas=settings.betas, weight_decay=settings.weight_decay)
        return model, optimizer, torch.Generator().manual_seed(123)

    model, optimizer, generator = fresh_run()
    for step in range(10):
        train_one_step(model, optimizer, tokens, settings, step, generator)

    resumed_model, resumed_optimizer, resumed_generator = fresh_run()
    for step in range(5):
        train_one_step(resumed_model, resumed_optimizer, tokens, settings, step, resumed_generator)
    save_checkpoint(tmp_path / "ckpt.pt", resumed_model, resumed_optimizer, 5, resumed_generator)
    resumed_model, resumed_optimizer, resumed_generator = fresh_run()
    start_step = load_checkpoint(tmp_path / "ckpt.pt", resumed_model, resumed_optimizer, resumed_generator)
    assert start_step == 5
    for step in range(start_step, 10):
        train_one_step(resumed_model, resumed_optimizer, tokens, settings, step, resumed_generator)

    for straight, resumed in zip(model.parameters(), resumed_model.parameters()):
        assert torch.equal(straight, resumed)


@pendiente_comando(6)
def test_datos_inexistentes_dan_error_claro(tmp_path):
    """ERR-datos."""
    result = subprocess.run(
        [sys.executable, "-m", "llm.train", "--data", str(tmp_path / "no-existe"), "--out", str(tmp_path / "run")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "no-existe" in result.stderr
    assert "Traceback" not in result.stderr
