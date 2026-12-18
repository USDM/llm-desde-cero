"""La fábrica de TK-gpu-2: el mismo código en CPU o GPU, en 32 o 16 bits, con números reales.

Aquí no hay GPU: todo se mide en la CPU (también bf16, que PyTorch soporta en CPU). `compute()` lo
usa scripts/visual_gpu.py.

Uso:  uv run python scripts/fabrica_gpu.py
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from test_f3_gpu import LOSSES_BEFORE_PHASE_3, clip_as_before_phase_3, ten_training_steps  # noqa: E402

from llm.device import autocast, pick_device, pick_precision  # noqa: E402
from llm.evaluation import perplexity  # noqa: E402
from llm.generate import load_trained_model  # noqa: E402
from llm.training.checkpoint import read_checkpoint  # noqa: E402
from llm.training.data import get_batch, load_tokens  # noqa: E402
from llm.training.loss import cross_entropy  # noqa: E402
from llm.training.optimizer import clip_gradient_norm  # noqa: E402

RUN = ROOT / "runs" / "tiny"


def compute() -> dict:
    data = {"palabras": ["x"]}
    # 1. Elegir dispositivo y precisión aquí.
    device = pick_device("auto")
    data["aqui"] = {"device": str(device), "precision": str(pick_precision("auto", device)).replace("torch.", ""),
                    "cuda": torch.cuda.is_available(), "torch": torch.__version__}
    try:
        pick_device("cuda")
        data["error_sin_gpu"] = None
    except ValueError as error:
        data["error_sin_gpu"] = str(error)

    # 2. Guardias: los números de antes, y bf16 al lado.
    fp32 = ten_training_steps(device=torch.device("cpu"), precision=torch.float32)
    bf16 = ten_training_steps(device=torch.device("cpu"), precision=torch.bfloat16)
    data["perdidas"] = {"antes": LOSSES_BEFORE_PHASE_3, "fp32": fp32, "bf16": bf16, "identicas": fp32 == LOSSES_BEFORE_PHASE_3,
                        "max_diferencia_bf16": max(abs(a - b) for a, b in zip(bf16, fp32))}

    # 3. Un paso real del modelo de runs/tiny en bf16, mirando los tipos.
    model, tokenizer, step = load_trained_model(RUN, None)
    tokens = load_tokens(ROOT / "data" / "tinystories-valid" / "train.npy")
    inputs, targets = get_batch(tokens, 32, model.context_length, torch.Generator().manual_seed(0))
    with autocast(device, torch.bfloat16):
        logits = model(inputs)
        hidden_type = str(model.token_embeddings(inputs).dtype)
        scores_type = str((model.token_embeddings(inputs[:1]) @ model.layers[0].attention.q_proj.weight.T).dtype)
    loss = cross_entropy(logits.float(), targets)
    loss.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    old_norm = clip_as_before_phase_3([type("P", (), {"grad": g.clone()})() for g in gradients], 1.0)
    for parameter, gradient in zip(model.parameters(), gradients):
        parameter.grad = gradient.clone()
    new_norm = clip_gradient_norm(model.parameters(), 1.0)
    with torch.no_grad():
        logits32 = model(inputs)
        loss32 = cross_entropy(logits32, targets).item()
    data["paso"] = {"lote": list(inputs.shape), "bytes_lote": inputs.numel() * inputs.element_size(), "tipo_logits": str(logits.dtype),
                    "tipo_embedding": hidden_type, "tipo_multiplicacion": scores_type, "perdida_bf16": round(loss.item(), 4),
                    "perdida_fp32": round(loss32, 4), "norma_antes": old_norm, "norma_ahora": new_norm,
                    "escala": min(1.0, 1.0 / (new_norm + 1e-6)), "max_logit_diferencia": round((logits.float() - logits32).abs().max().item(), 4)}

    # 4. Cuánto se redondea un peso real al pasar a bf16.
    weight = model.layers[0].attention.q_proj.weight.detach()
    relative = ((weight.to(torch.bfloat16).float() - weight).abs() / weight.abs().clamp_min(1e-12))
    data["redondeo"] = {"ejemplos": [[round(w, 7), round(float(torch.tensor(w).to(torch.bfloat16)), 7)] for w in weight.flatten()[:6].tolist()],
                        "error_medio": round(relative.mean().item() * 100, 3), "error_max": round(relative.max().item() * 100, 3)}

    # 5. Velocidad en la CPU: fp32 frente a bf16 (en CPU, bf16 no suele ganar: no tiene los circuitos de la GPU).
    speeds = {}
    for name, precision in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        times = []
        for _ in range(4):
            started = time.perf_counter()
            with torch.no_grad(), autocast(device, precision):
                model(inputs)
            times.append(time.perf_counter() - started)
        speeds[name] = round(inputs.numel() / min(times))
    data["velocidad_cpu"] = speeds

    # 6. Checkpoint portable y ventanas para comparar.
    checkpoint = read_checkpoint(sorted(RUN.glob("step_*.pt"))[-1])
    data["checkpoint"] = {"device": str(next(iter(checkpoint["model"].values())).device), "paso": checkpoint["step"]}
    validation = load_tokens(ROOT / "data" / "tinystories-valid" / "val.npy")
    windows = {}
    for window in (32, 64, 128):
        loss_w, value = perplexity(model, validation, number_of_windows=512, window=window)
        windows[window] = {"perdida": round(loss_w, 4), "perplejidad": round(value, 2)}
    data["ventanas"] = windows
    data["paso_modelo"] = step
    return data


if __name__ == "__main__":
    d = compute()
    print(f"━━ Aquí: dispositivo {d['aqui']['device']} · precisión {d['aqui']['precision']} · ¿GPU? {d['aqui']['cuda']} · torch {d['aqui']['torch']}")
    print(f"   pedir --device cuda: {d['error_sin_gpu']}")
    p = d["perdidas"]
    print("\n━━ Guardia: 10 pasos en CPU")
    for i, (a, b, c) in enumerate(zip(p["antes"], p["fp32"], p["bf16"]), 1):
        print(f"   paso {i:>2}: antes {a:.10f} · ahora fp32 {b:.10f} · bf16 {c:.4f} (Δ {c - b:+.4f})")
    print(f"   ¿idénticas? {p['identicas']} · diferencia máxima bf16 {p['max_diferencia_bf16']:.4f}")
    s = d["paso"]
    print(f"\n━━ Un paso del modelo de runs/tiny con autocast bf16 (lote {s['lote']}, {s['bytes_lote']:,} bytes)")
    print(f"   Embedding sale en {s['tipo_embedding']} · una multiplicación sale en {s['tipo_multiplicacion']} · puntuaciones {s['tipo_logits']}")
    print(f"   pérdida (en 32 bits) {s['perdida_bf16']} · la misma en fp32 {s['perdida_fp32']} · puntuación que más cambia: {s['max_logit_diferencia']}")
    print(f"   recorte: norma antes {s['norma_antes']!r} · ahora {s['norma_ahora']!r} · factor {s['escala']:.6f}")
    r = d["redondeo"]
    print(f"\n━━ Pesos de W_Q en bf16: {r['ejemplos']} · error medio {r['error_medio']} % · máximo {r['error_max']} %")
    print(f"\n━━ Velocidad hacia delante en esta CPU: {d['velocidad_cpu']} tokens/s")
    print(f"\n━━ Checkpoint leído en {d['checkpoint']['device']} (paso {d['checkpoint']['paso']})")
    print("━━ Perplejidad de runs/tiny según el largo de la ventana: " + " · ".join(f"{w}: {v['perplejidad']}" for w, v in d["ventanas"].items()))
