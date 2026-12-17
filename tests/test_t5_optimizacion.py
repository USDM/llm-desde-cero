"""Promesas de la pérdida y el optimizador (TK-transformer-5). Spec: AC-perdida, AC-adamw, AC-lr-clip, AC-sobreajuste."""

import math

import torch
import torch.nn.functional as F

from conftest import pendiente, tiny_model_config
from llm.model.transformer import TransformerLM
from llm.training.loss import cross_entropy
from llm.training.optimizer import AdamW, clip_gradient_norm, cosine_learning_rate

torch.manual_seed(0)


@pendiente(5)
def test_perdida_igual_que_la_oficial_incluso_con_numeros_enormes():
    logits = torch.randn(4, 7, 50)
    targets = torch.randint(0, 50, (4, 7))
    assert torch.allclose(cross_entropy(logits, targets), F.cross_entropy(logits.view(-1, 50), targets.view(-1)), atol=1e-5)
    huge = logits * 1e4
    result = cross_entropy(huge, targets)
    assert torch.isfinite(result)
    assert torch.allclose(result, F.cross_entropy(huge.view(-1, 50), targets.view(-1)), rtol=1e-4)


@pendiente(5)
def test_adamw_deja_los_mismos_pesos_que_el_de_pytorch():
    torch.manual_seed(1)
    ours = torch.nn.Linear(6, 3)
    official = torch.nn.Linear(6, 3)
    official.load_state_dict(ours.state_dict())
    our_optimizer = AdamW(ours.parameters(), learning_rate=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    official_optimizer = torch.optim.AdamW(official.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    for _ in range(10):
        inputs = torch.randn(4, 6)
        for model, optimizer in ((ours, our_optimizer), (official, official_optimizer)):
            optimizer.zero_grad()
            model(inputs).pow(2).sum().backward()
            optimizer.step()
    for our_parameter, official_parameter in zip(ours.parameters(), official.parameters()):
        assert torch.allclose(our_parameter, official_parameter, atol=1e-6)


@pendiente(5)
def test_programa_de_learning_rate_calculado_a_mano():
    settings = dict(max_learning_rate=1.0, min_learning_rate=0.1, warmup_steps=10, total_steps=110)
    assert cosine_learning_rate(0, **settings) == 0.0
    assert math.isclose(cosine_learning_rate(5, **settings), 0.5)            # mitad del warmup
    assert math.isclose(cosine_learning_rate(10, **settings), 1.0)           # fin del warmup: el máximo
    assert math.isclose(cosine_learning_rate(60, **settings), 0.55)          # mitad del coseno: (1 + 0,1) / 2
    assert math.isclose(cosine_learning_rate(110, **settings), 0.1)          # final: el mínimo
    assert math.isclose(cosine_learning_rate(500, **settings), 0.1)          # después: se queda en el mínimo


@pendiente(5)
def test_recorte_de_gradiente_igual_que_el_de_pytorch():
    ours, official = torch.nn.Linear(5, 5), torch.nn.Linear(5, 5)
    official.load_state_dict(ours.state_dict())
    inputs = torch.randn(3, 5) * 100
    for model in (ours, official):
        model(inputs).sum().backward()
    our_norm = clip_gradient_norm(ours.parameters(), max_norm=1.0)
    official_norm = torch.nn.utils.clip_grad_norm_(official.parameters(), max_norm=1.0)
    assert math.isclose(our_norm, official_norm.item(), rel_tol=1e-5)
    for our_parameter, official_parameter in zip(ours.parameters(), official.parameters()):
        assert torch.allclose(our_parameter.grad, official_parameter.grad, atol=1e-6)


@pendiente(5)
def test_un_modelo_minusculo_memoriza_un_lote():
    """AC-sobreajuste: si todo encaja, el modelo puede aprenderse de memoria unos pocos ejemplos."""
    torch.manual_seed(0)
    config = tiny_model_config()
    model = TransformerLM(config)
    optimizer = AdamW(model.parameters(), learning_rate=3e-3, weight_decay=0.0)
    batch = torch.randint(0, config.vocab_size, (4, config.context_length + 1))
    inputs, targets = batch[:, :-1], batch[:, 1:]
    for _ in range(300):
        optimizer.zero_grad()
        loss = cross_entropy(model(inputs), targets)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.5
