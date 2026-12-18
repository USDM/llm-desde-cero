"""Promesas de la fase 3 (FEAT-entrenamiento-gpu). Spec: specs/FEAT-entrenamiento-gpu/02b-module-v1.md.

Aquí no hay GPU: todo se comprueba en la CPU. Lo que solo puede verse en una GPU de verdad
(AC-humo, AC-medido) se comprueba a mano en los PRs 5 y 6.
"""

import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import FIXTURES, pendiente_comando_f3, pendiente_f3, tiny_model_config
from llm.compare import summarize_run
from llm.device import pick_device, pick_precision
from llm.evaluation import perplexity
from llm.generate import load_trained_model
from llm.model.transformer import ModelConfig, TransformerLM, count_parameters, expected_parameter_count
from llm.tokenizer import Tokenizer, train_bpe
from llm.training.checkpoint import read_checkpoint, save_checkpoint
from llm.training.data import load_tokens, prepare_token_files
from llm.training.loop import TrainingSettings, train_one_step
from llm.training.loss import cross_entropy
from llm.training.optimizer import AdamW, clip_gradient_norm

# Pérdidas de 10 pasos en CPU con el código de ANTES de la fase 3 (apuntadas el 2026-12-18 con
# ten_training_steps() sin opciones). AC-cpu-identico: después de la fase 3 tienen que salir iguales.
LOSSES_BEFORE_PHASE_3 = [5.828734397888184, 5.808666706085205, 5.707415580749512, 5.707359790802002, 5.748167514801025,
                         5.739544868469238, 5.727832317352295, 5.825669765472412, 5.757162094116211, 5.798702239990234]


def ten_training_steps(**options) -> list[float]:
    config = tiny_model_config()
    tokens = np.random.default_rng(0).integers(0, config.vocab_size, 5000).astype(np.uint16)
    settings = TrainingSettings(batch_size=4, warmup_steps=2, total_steps=10, grad_clip=0.5)  # 0,5: para que recorte
    torch.manual_seed(0)
    model = TransformerLM(config)
    optimizer = AdamW(model.parameters(), learning_rate=settings.max_learning_rate, betas=settings.betas, weight_decay=settings.weight_decay)
    generator = torch.Generator().manual_seed(123)
    return [train_one_step(model, optimizer, tokens, settings, step, generator, **options) for step in range(10)]


def small_tokenizer_dir(tmp_path):
    vocab, merges = train_bpe(FIXTURES / "corpus_pequeno.txt", vocab_size=300)
    Tokenizer(vocab, merges).save(tmp_path / "tok")
    return tmp_path / "tok"


def run_command(*arguments) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", *map(str, arguments)], capture_output=True, text=True)


# ------------------------------------------------------------------ TK-gpu-2: el código corre en GPU
def test_en_cpu_las_perdidas_son_las_de_antes():
    """AC-cpu-identico (guardia): ya pasa hoy y tiene que seguir pasando tras TK-gpu-2."""
    assert ten_training_steps() == LOSSES_BEFORE_PHASE_3


@pendiente_f3(2)
def test_en_cpu_fp32_pidiendolo_explicitamente_tambien():
    """AC-cpu-identico: con device=cpu y precisión float32 explícitos, los mismos números exactos."""
    assert ten_training_steps(device=torch.device("cpu"), precision=torch.float32) == LOSSES_BEFORE_PHASE_3


def clip_as_before_phase_3(parameters, max_norm):
    """Copia literal del clip_gradient_norm de antes de la fase 3 (con un .item() por tensor)."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    total_norm = math.sqrt(sum(gradient.pow(2).sum().item() for gradient in gradients))
    scale = max_norm / (total_norm + 1e-6)
    if scale < 1:
        for gradient in gradients:
            gradient.mul_(scale)
    return total_norm


@pytest.mark.parametrize("max_norm", [0.01, 1000.0], ids=["recorta", "no-recorta"])
def test_el_recorte_da_lo_mismo_que_antes(max_norm):
    """AC-clip (guardia): misma norma y mismos gradientes, recorte o no."""
    generator = torch.Generator().manual_seed(0)
    shapes = [(64, 32), (32,), (300, 32)]

    def parameters_with_gradients():
        generator.manual_seed(0)
        parameters = [torch.nn.Parameter(torch.zeros(shape)) for shape in shapes]
        for parameter in parameters:
            parameter.grad = torch.randn(parameter.shape, generator=generator)
        return parameters

    before, now = parameters_with_gradients(), parameters_with_gradients()
    norm_before = clip_as_before_phase_3(before, max_norm)
    norm_now = float(clip_gradient_norm(now, max_norm))
    assert norm_now == pytest.approx(norm_before, rel=1e-6)
    for old, new in zip(before, now):
        assert torch.equal(old.grad, new.grad)


@pendiente_f3(2)
def test_bf16_en_cpu_se_queda_cerca_de_fp32():
    """AC-bf16-cpu: las multiplicaciones en 16 bits; la pérdida, finita y a menos de 0,05 de la de fp32."""
    losses = ten_training_steps(device=torch.device("cpu"), precision=torch.bfloat16)
    assert all(math.isfinite(loss) for loss in losses)
    assert max(abs(a - b) for a, b in zip(losses, LOSSES_BEFORE_PHASE_3)) < 0.05


@pendiente_f3(2)
def test_un_checkpoint_se_carga_en_el_dispositivo_pedido(tmp_path):
    """AC-checkpoint-device: map_location al leer; los pesos llegan iguales."""
    model = TransformerLM(tiny_model_config())
    optimizer = AdamW(model.parameters())
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, 3, torch.Generator())
    checkpoint = read_checkpoint(tmp_path / "ckpt.pt", device=torch.device("cpu"))
    for name, tensor in model.state_dict().items():
        assert checkpoint["model"][name].device.type == "cpu"
        assert torch.equal(checkpoint["model"][name], tensor)


@pendiente_f3(2)
def test_auto_sin_gpu_elige_cpu_y_32_bits(monkeypatch):
    """BEH-train-gpu: auto = GPU si hay; si no, CPU con float32."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device = pick_device("auto")
    assert device.type == "cpu"
    assert pick_precision("auto", device) == torch.float32


@pendiente_f3(2)
def test_auto_en_gpu_con_bf16_elige_bf16(monkeypatch):
    """BEH-train-gpu: en una GPU que soporta bf16, auto = bfloat16."""
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *args, **kwargs: True)
    assert pick_precision("auto", torch.device("cuda")) == torch.bfloat16


@pendiente_f3(2)
def test_pedir_gpu_sin_gpu_da_un_error_claro(monkeypatch):
    """ERR-sin-gpu."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="GPU"):
        pick_device("cuda")


@pendiente_f3(2)
def test_bf16_en_una_gpu_sin_bf16_da_un_error_claro(monkeypatch):
    """ERR-sin-bf16: el mensaje sugiere fp32."""
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *args, **kwargs: False)
    with pytest.raises(ValueError, match="fp32"):
        pick_precision("bf16", torch.device("cuda"))


@pendiente_f3(2)
def test_perplejidad_con_ventanas_mas_cortas_que_el_contexto():
    """AC-window / R-comparar-128: ventanas de 8 en un modelo de contexto 16 = la cuenta a mano."""
    torch.manual_seed(0)
    model = TransformerLM(tiny_model_config())
    tokens = np.random.default_rng(1).integers(0, 300, 2000).astype(np.uint16)
    loss, value = perplexity(model, tokens, number_of_windows=6, window=8)
    chunks = torch.from_numpy(tokens[: 6 * 8 + 1].astype(np.int64))
    windows = torch.stack([chunks[i * 8: i * 8 + 9] for i in range(6)])
    with torch.no_grad():
        expected = cross_entropy(model(windows[:, :-1]), windows[:, 1:]).item()
    assert loss == pytest.approx(expected, rel=1e-5)
    assert value == pytest.approx(math.exp(expected), rel=1e-5)


@pendiente_comando_f3(2)
def test_los_flags_de_tamano_crean_el_modelo_pedido(tmp_path):
    """AC-tamano: el modelo pedido queda en run.json y generate/evaluate lo reconstruyen solos."""
    tokenizer_dir = small_tokenizer_dir(tmp_path)
    data_dir = tmp_path / "datos"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    np.save(data_dir / "train.npy", rng.integers(0, 300, 3000).astype(np.uint16))
    np.save(data_dir / "val.npy", rng.integers(0, 300, 600).astype(np.uint16))
    result = run_command("llm.train", "--data", data_dir, "--out", tmp_path / "run", "--tokenizer", tokenizer_dir,
                         "--device", "cpu", "--d-model", 32, "--layers", 1, "--heads", 2, "--d-ff", 48, "--context", 24,
                         "--steps", 2, "--warmup", 1, "--batch-size", 2, "--eval-every", 1, "--checkpoint-every", 2)
    assert result.returncode == 0, result.stderr
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    expected = ModelConfig(vocab_size=300, context_length=24, d_model=32, num_layers=1, num_heads=2, d_ff=48)
    assert run["model"] == {**run["model"], "context_length": 24, "d_model": 32, "num_layers": 1, "num_heads": 2, "d_ff": 48}
    model, _, step = load_trained_model(tmp_path / "run", None)
    assert step == 2
    assert count_parameters(model) == expected_parameter_count(expected)
    assert "cpu" in result.stdout


# ------------------------------------------------------------------ TK-gpu-3: datos completos
def repeated_corpus(tmp_path, times: int = 6):
    path = tmp_path / "corpus.txt"
    path.write_text((FIXTURES / "corpus_pequeno.txt").read_text(encoding="utf-8") * times, encoding="utf-8")
    return path


@pendiente_f3(3)
def test_preparar_en_paralelo_da_exactamente_los_mismos_tokens(tmp_path):
    """AC-prepare: 1 trabajador = 4 trabajadores."""
    tokenizer_dir, corpus = small_tokenizer_dir(tmp_path), repeated_corpus(tmp_path)
    prepare_token_files(tokenizer_dir, corpus, tmp_path / "uno", workers=1)
    prepare_token_files(tokenizer_dir, corpus, tmp_path / "cuatro", workers=4)
    for filename in ("train.npy", "val.npy"):
        assert np.array_equal(load_tokens(tmp_path / "uno" / filename), load_tokens(tmp_path / "cuatro" / filename))


@pendiente_f3(3)
def test_validation_from_copia_la_validacion_y_entrena_con_todo(tmp_path):
    """BEH-datos-completos / R-validacion-comun: todo el fichero para entrenar; la validación de siempre, byte a byte."""
    tokenizer_dir, corpus = small_tokenizer_dir(tmp_path), repeated_corpus(tmp_path)
    source = tmp_path / "val_de_siempre.npy"
    np.save(source, np.arange(50, dtype=np.uint16))
    train_count, validation_count = prepare_token_files(tokenizer_dir, corpus, tmp_path / "datos", validation_from=source, workers=2)
    assert (tmp_path / "datos" / "val.npy").read_bytes() == source.read_bytes()
    assert validation_count == 50
    assert train_count == len(Tokenizer.from_dir(tokenizer_dir).encode(corpus.read_text(encoding="utf-8")))


@pendiente_f3(3)
def test_validation_from_inexistente_da_un_error_claro(tmp_path):
    """ERR-validacion."""
    with pytest.raises(FileNotFoundError, match="no_existe"):
        prepare_token_files(small_tokenizer_dir(tmp_path), repeated_corpus(tmp_path), tmp_path / "datos",
                            validation_from=tmp_path / "no_existe.npy")


@pendiente_comando_f3(3)
def test_comando_prepare_con_workers_y_validation_from(tmp_path):
    """BEH-datos-completos desde la línea de comandos."""
    source = tmp_path / "val.npy"
    np.save(source, np.arange(40, dtype=np.uint16))
    result = run_command("llm.data", "prepare", "--tokenizer", small_tokenizer_dir(tmp_path), "--input", repeated_corpus(tmp_path),
                         "--out", tmp_path / "datos", "--workers", 2, "--validation-from", source)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "datos" / "val.npy").read_bytes() == source.read_bytes()


# ------------------------------------------------------------------ TK-gpu-4: comparar entrenamientos
def fake_run(tmp_path, name: str, final_validation: float):
    run_dir = tmp_path / name
    run_dir.mkdir()
    config = tiny_model_config()
    run = {"model": {"vocab_size": 300, "context_length": 16, "d_model": 32, "num_layers": 2, "num_heads": 4, "d_ff": 64, "rope_theta": 10000.0},
           "settings": {"batch_size": 4, "max_learning_rate": 0.003, "min_learning_rate": 0.0003, "warmup_steps": 1,
                        "total_steps": 2, "weight_decay": 0.1, "betas": [0.9, 0.95], "grad_clip": 1.0},
           "data": "x", "tokenizer": "y", "seed": 0}
    (run_dir / "run.json").write_text(json.dumps(run))
    lines = [{"step": 0, "val_loss": 5.7}, {"step": 1, "loss": 5.6, "lr": 0.003, "elapsed_s": 30.0},
             {"step": 2, "loss": 5.4, "lr": 0.0003, "elapsed_s": 60.0, "val_loss": 5.3},
             {"step": 2, "val_loss": final_validation, "final": True}]
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return run_dir, config


@pendiente_f3(4)
def test_compare_resume_un_entrenamiento(tmp_path):
    """BEH-barrido: parámetros, tokens vistos, validación final y minutos de un entrenamiento."""
    run_dir, config = fake_run(tmp_path, "lr-0.003", 5.2)
    row = summarize_run(run_dir)
    assert row["nombre"] == "lr-0.003"
    assert row["parametros"] == expected_parameter_count(config)
    assert row["tokens_vistos"] == 2 * 4 * 16  # pasos × lote × contexto
    assert row["validacion"] == 5.2
    assert row["minutos"] == 1.0
    assert row["lr"] == 0.003 and row["lote"] == 4


@pendiente_comando_f3(4)
def test_comando_compare_imprime_la_tabla_y_guarda_json(tmp_path):
    """BEH-barrido desde la línea de comandos."""
    first, _ = fake_run(tmp_path, "lr-0.001", 5.4)
    second, _ = fake_run(tmp_path, "lr-0.003", 5.2)
    result = run_command("llm.compare", "--runs", first, second, "--out", tmp_path / "tabla.json")
    assert result.returncode == 0, result.stderr
    assert "lr-0.001" in result.stdout and "lr-0.003" in result.stdout
    rows = json.loads((tmp_path / "tabla.json").read_text())
    assert [row["nombre"] for row in rows] == ["lr-0.001", "lr-0.003"]
