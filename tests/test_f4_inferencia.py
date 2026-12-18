"""Promesas de la fase 4 (FEAT-inferencia-evaluacion). Spec: specs/FEAT-inferencia-evaluacion/02b-module-v1.md."""

import math
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from conftest import FIXTURES, pendiente_comando_f4, pendiente_f4, tiny_model_config
from llm.evaluation import build_cloze_exam, perplexity, score_cloze_exam
from llm.model.generation import choose_next_token, filter_logits, generate
from llm.model.transformer import GenerationCache, TransformerLM
from llm.tokenizer import Tokenizer, train_bpe

torch.manual_seed(0)


# ------------------------------------------------------------------ TK-inferencia-2: KV cache
@pendiente_f4(2)
def test_con_cache_salen_las_mismas_puntuaciones():
    """AC-cache-logits: de una vez = token a token con caché."""
    model = TransformerLM(tiny_model_config())
    token_ids = torch.randint(0, 300, (1, 10))
    all_at_once = model(token_ids)
    cache = GenerationCache(model.config)
    pieces = [model(token_ids[:, :4], cache=cache)]  # el comienzo de una vez
    for position in range(4, 10):
        pieces.append(model(token_ids[:, position:position + 1], cache=cache))  # luego de uno en uno
    assert cache.length == 10
    assert torch.allclose(torch.cat(pieces, dim=1), all_at_once, atol=1e-5)


@pendiente_f4(2)
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_con_y_sin_cache_el_mismo_texto_incluso_pasando_la_ventana(temperature):
    """AC-cache-texto: contexto 16, 3 de comienzo + 40 nuevos → se pasa de la ventana."""
    model = TransformerLM(tiny_model_config())
    with_cache = generate(model, [1, 2, 3], 40, temperature, generator=torch.Generator().manual_seed(5), use_cache=True)
    without_cache = generate(model, [1, 2, 3], 40, temperature, generator=torch.Generator().manual_seed(5), use_cache=False)
    assert with_cache == without_cache


@pendiente_f4(2)
def test_pasarse_del_contexto_con_cache_da_error():
    """ERR-cache-llena."""
    model = TransformerLM(tiny_model_config())
    cache = GenerationCache(model.config)
    model(torch.zeros(1, model.context_length, dtype=torch.long), cache=cache)
    with pytest.raises(ValueError, match="contexto"):
        model(torch.zeros(1, 1, dtype=torch.long), cache=cache)


# ------------------------------------------------------------------ TK-inferencia-3: top-k y top-p
@pendiente_f4(3)
def test_top_k_1_es_elegir_la_mas_probable():
    """AC-topk."""
    logits = torch.randn(50)
    for seed in range(20):
        assert choose_next_token(logits, 1.0, torch.Generator().manual_seed(seed), top_k=1) == int(logits.argmax())


@pendiente_f4(3)
def test_top_k_5_nunca_elige_fuera_de_las_5_mejores():
    """AC-topk."""
    logits = torch.randn(50)
    best_five = set(logits.topk(5).indices.tolist())
    generator = torch.Generator().manual_seed(0)
    chosen = {choose_next_token(logits, 1.0, generator, top_k=5) for _ in range(200)}
    assert chosen <= best_five


@pendiente_f4(3)
def test_top_p_ejemplo_a_mano():
    """AC-topp: [50 %, 30 %, 15 %, 5 %] con p = 0,7 → solo quedan las dos primeras."""
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    filtered = filter_logits(logits, top_p=0.7)
    assert torch.isfinite(filtered[:2]).all()
    assert torch.isinf(filtered[2:]).all()
    generator = torch.Generator().manual_seed(0)
    chosen = {choose_next_token(logits, 1.0, generator, top_p=0.7) for _ in range(300)}
    assert chosen == {0, 1}


@pendiente_f4(3)
def test_top_p_muy_pequeno_es_elegir_la_mas_probable():
    """AC-topp."""
    logits = torch.randn(50)
    assert choose_next_token(logits, 1.0, torch.Generator().manual_seed(3), top_p=1e-6) == int(logits.argmax())


@pendiente_f4(3)
@pytest.mark.parametrize("arguments", [{"top_k": 0}, {"top_p": 0.0}, {"top_p": 1.5}])
def test_filtros_invalidos_dan_error(arguments):
    """ERR-filtros."""
    with pytest.raises(ValueError):
        filter_logits(torch.randn(10), **arguments)


# ------------------------------------------------------------------ TK-inferencia-4: evaluación
class EvenModel(nn.Module):
    """Reparte igual entre todas las palabras: su perplejidad tiene que ser el tamaño del vocabulario."""

    def __init__(self, vocab_size: int, context_length: int = 16) -> None:
        super().__init__()
        self.vocab_size, self.context_length = vocab_size, context_length

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*token_ids.shape, self.vocab_size)


class OracleModel(nn.Module):
    """Sabe la respuesta de cada pregunta del examen: tiene que sacar un 100 %."""

    def __init__(self, exam: list[dict], vocab_size: int, context_length: int) -> None:
        super().__init__()
        self.answers = {tuple(question["context"]): question["answer"] for question in exam}
        self.vocab_size, self.context_length = vocab_size, context_length

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(*token_ids.shape, self.vocab_size)
        for row, ids in enumerate(token_ids.tolist()):
            logits[row, -1, self.answers[tuple(ids)]] = 10.0
        return logits


def small_tokenizer_and_tokens(tmp_path) -> tuple[Tokenizer, np.ndarray]:
    vocab, merges = train_bpe(FIXTURES / "corpus_pequeno.txt", vocab_size=400)
    tokenizer = Tokenizer(vocab, merges)
    text = (FIXTURES / "corpus_pequeno.txt").read_text(encoding="utf-8") * 5
    return tokenizer, np.array(tokenizer.encode(text), dtype=np.uint16)


@pendiente_f4(4)
def test_perplejidad_de_un_modelo_que_reparte_igual_es_el_vocabulario():
    """AC-perplejidad."""
    tokens = np.random.default_rng(0).integers(0, 300, 2000).astype(np.uint16)
    loss, value = perplexity(EvenModel(300), tokens, number_of_windows=20, batch_size=4)
    assert math.isclose(loss, math.log(300), rel_tol=1e-5)
    assert math.isclose(value, 300, rel_tol=1e-4)


@pendiente_f4(4)
def test_perplejidad_es_e_elevado_a_la_perdida():
    """AC-perplejidad."""
    tokens = np.random.default_rng(0).integers(0, 300, 2000).astype(np.uint16)
    loss, value = perplexity(TransformerLM(tiny_model_config()), tokens, number_of_windows=10, batch_size=4)
    assert math.isclose(value, math.exp(loss), rel_tol=1e-6)


@pendiente_f4(4)
def test_el_examen_es_siempre_el_mismo_y_esta_bien_formado(tmp_path):
    """AC-examen / R-examen."""
    tokenizer, tokens = small_tokenizer_and_tokens(tmp_path)
    exam = build_cloze_exam(tokens, tokenizer, number_of_questions=10, context_tokens=8)
    assert exam == build_cloze_exam(tokens, tokenizer, number_of_questions=10, context_tokens=8)
    assert len(exam) == 10
    end_of_text_id = tokenizer.id_by_piece[b"<|endoftext|>"]
    for question in exam:
        assert len(question["context"]) == 8
        assert end_of_text_id not in question["context"]  # contexto del mismo cuento
        answer = tokenizer.decode([question["answer"]])
        assert answer.startswith(" ") and answer[1:].isalpha() and len(answer) >= 4  # palabra entera de ≥ 3 letras


@pendiente_f4(4)
def test_un_modelo_que_sabe_las_respuestas_saca_100(tmp_path):
    """AC-examen."""
    tokenizer, tokens = small_tokenizer_and_tokens(tmp_path)
    exam = build_cloze_exam(tokens, tokenizer, number_of_questions=10, context_tokens=8)
    assert score_cloze_exam(OracleModel(exam, 400, 16), exam) == {"top1": 1.0, "top5": 1.0}


@pendiente_comando_f4(4)
def test_evaluate_sin_entrenamiento_da_error_claro(tmp_path):
    """Comando llm.evaluate con una carpeta que no existe."""
    result = subprocess.run([sys.executable, "-m", "llm.evaluate", "--run", str(tmp_path / "no-existe")], capture_output=True, text=True)
    assert result.returncode != 0
    assert "no-existe" in result.stderr
    assert "Traceback" not in result.stderr
