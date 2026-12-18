"""La fábrica de las promesas de la fase 3 (TK-gpu-1): qué se promete y cuánto costará.

Lee los propios tests (tests/test_f3_gpu.py) y calcula, con la fórmula del modelo, los 4 tamaños de
la ley de escala y su coste estimado. `compute()` lo usa scripts/visual_suite_gpu.py.

Uso:  uv run python scripts/fabrica_suite_gpu.py
"""

import ast
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from llm.model.transformer import ModelConfig, expected_parameter_count  # noqa: E402
from test_f3_gpu import LOSSES_BEFORE_PHASE_3  # noqa: E402

TESTS = ROOT / "tests" / "test_f3_gpu.py"
MARKERS = ("pendiente_f3", "pendiente_comando_f3")
SIZES = {"XS": (64, 2, 2, 192), "S": (128, 4, 4, 384), "M": (256, 6, 4, 768), "L": (384, 6, 6, 1024)}  # d_model, capas, cabezas, d_ff
TOKENS_PER_PARAMETER = 20          # regla de Chinchilla (D-tokens-por-parametro)
ASSUMED_TOKENS_PER_SECOND = 100_000  # NFR-velocidad: lo mínimo que pedimos a una RTX 4090 con el modelo L
ASSUMED_USD_PER_HOUR = 0.70          # estimación de alquiler de una RTX 4090 (se confirmará al alquilar)
RTX_4090_BF16_TFLOPS = 165           # pico teórico de las multiplicaciones en bf16 (ficha técnica de NVIDIA)


def read_promises() -> list[dict]:
    promises = []
    for node in ast.parse(TESTS.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            ticket = next((d.args[0].value for d in node.decorator_list
                           if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in MARKERS), None)
            promises.append({"test": node.name, "ticket": ticket, "promesa": (ast.get_docstring(node) or "").split("\n")[0]})
    return promises


def compute() -> dict:
    sizes = []
    for name, (d_model, layers, heads, d_ff) in SIZES.items():
        config = ModelConfig(context_length=256, d_model=d_model, num_layers=layers, num_heads=heads, d_ff=d_ff)
        parameters = expected_parameter_count(config)
        tokens = TOKENS_PER_PARAMETER * parameters
        flops = 6 * parameters * tokens  # ≈ 2 hacia delante + 4 hacia atrás, por parámetro y token
        seconds = tokens / ASSUMED_TOKENS_PER_SECOND
        sizes.append({"nombre": name, "d_model": d_model, "capas": layers, "cabezas": heads, "d_ff": d_ff, "parametros": parameters,
                      "embedding": 2 * config.vocab_size * d_model, "tokens": tokens, "flops": flops, "minutos": round(seconds / 60, 1),
                      "usd": round(seconds / 3600 * ASSUMED_USD_PER_HOUR, 2)})
    metrics = [json.loads(line) for line in (ROOT / "runs" / "tiny" / "metrics.jsonl").read_text().splitlines()]
    cpu_speed = statistics.median(m["tokens_per_s"] for m in metrics if "tokens_per_s" in m)
    pytest_line = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, cwd=ROOT).stdout.strip().splitlines()[-1]
    return {"palabras": ["x"], "promesas": read_promises(), "pytest": pytest_line, "perdidas_antes": LOSSES_BEFORE_PHASE_3,
            "tamanos": sizes, "tokens_por_parametro": TOKENS_PER_PARAMETER, "velocidad_gpu": ASSUMED_TOKENS_PER_SECOND,
            "usd_hora": ASSUMED_USD_PER_HOUR, "tflops": RTX_4090_BF16_TFLOPS, "velocidad_cpu": round(cpu_speed),
            "lote_bytes": 32 * 256 * 8, "presupuesto": 25}


if __name__ == "__main__":
    data = compute()
    by_ticket: dict = {}
    for promise in data["promesas"]:
        by_ticket.setdefault(promise["ticket"], []).append(promise)
    for ticket, promises in by_ticket.items():
        print(f"\n━━ {'guardia (ya en verde)' if ticket is None else f'TK-gpu-{ticket}'}")
        for p in promises:
            print(f"   {p['test']}\n        {p['promesa']}")
    print("\n━━ Pérdidas de referencia (10 pasos en CPU, código de antes):", data["perdidas_antes"])
    print(f"\n━━ Ley de escala: 4 tamaños con contexto 256 y {data['tokens_por_parametro']} tokens por parámetro")
    for s in data["tamanos"]:
        print(f"   {s['nombre']:>2}: d={s['d_model']:>3} capas={s['capas']} cabezas={s['cabezas']} d_ff={s['d_ff']:>4} → {s['parametros']:>10,} parámetros "
              f"({s['embedding'] / s['parametros']:.0%} en las tablas de palabras) · {s['tokens']:>11,} tokens · {s['flops']:.2e} FLOP · "
              f"{s['minutos']} min a {data['velocidad_gpu']:,} tokens/s · {s['usd']} USD")
    total_minutes = sum(s["minutos"] for s in data["tamanos"])
    print(f"   total: {total_minutes:.1f} min ≈ {sum(s['usd'] for s in data['tamanos']):.2f} USD (a {data['usd_hora']} USD/h, estimado)")
    print(f"\n━━ Velocidad en esta CPU (runs/tiny, mediana): {data['velocidad_cpu']:,} tokens/s · pedido a la GPU: {data['velocidad_gpu']:,} tokens/s "
          f"({data['velocidad_gpu'] / data['velocidad_cpu']:.0f} veces más)")
    print(f"\n━━ {data['pytest']}")
