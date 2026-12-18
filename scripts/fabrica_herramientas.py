"""La fábrica de TK-gpu-4: el plan de la sesión de GPU, con las mismas cuentas que los scripts.

Lee los resultados del ensayo en CPU (runs/humo y runs/ensayo-resultados, hechos con
`DEVICE=cpu bash scripts/gpu/prueba_humo.sh` y `ENSAYO=1 DEVICE=cpu bash scripts/gpu/barrido.sh todo`)
y calcula, para la GPU, los pasos, el calentamiento y el tiempo de cada entrenamiento.
`compute()` lo usa scripts/visual_herramientas.py.

Uso:  uv run python scripts/fabrica_herramientas.py
"""

import json
from pathlib import Path

from llm.compare import summarize_run
from llm.model.transformer import ModelConfig, expected_parameter_count

ROOT = Path(__file__).parent.parent
CONTEXT, USD_PER_HOUR, SPEED = 256, 0.70, 100_000  # mismos supuestos que la fábrica de TK-gpu-1 (se medirán en la prueba de humo)
LRS, BATCHES, SWEEP_TOKENS = [3e-4, 1e-3, 3e-3, 1e-2], [32, 64, 128], 20_000_000
SIZES = {"XS": (64, 2, 2, 192), "S": (128, 4, 4, 384), "M": (256, 6, 4, 768), "L": (384, 6, 6, 1024)}
MINUTES_CAP = {"XS": 15, "S": 30, "M": 60, "L": 120}


def schedule(tokens: int, batch: int, checkpoints: int) -> dict:
    """Las mismas cuentas que la función entrenar() de scripts/gpu/barrido.sh."""
    steps = max(4, tokens // (batch * CONTEXT))
    warmup = max(10, steps // 50)
    if warmup >= steps:
        warmup = steps // 4 + 1
    return {"pasos": steps, "calentamiento": warmup, "medir_cada": max(1, steps // 20), "guardar_cada": max(1, steps // checkpoints),
            "minutos": round(tokens / SPEED / 60, 1)}


def compute() -> dict:
    sweep = [{"lr": lr, "lote": b, **schedule(SWEEP_TOKENS, b, 1)} for lr in LRS for b in BATCHES]
    scale = []
    for name, (d, layers, heads, d_ff) in SIZES.items():
        parameters = expected_parameter_count(ModelConfig(context_length=CONTEXT, d_model=d, num_layers=layers, num_heads=heads, d_ff=d_ff))
        scale.append({"nombre": name, "parametros": parameters, "tokens": 20 * parameters, "tope": MINUTES_CAP[name], **schedule(20 * parameters, 64, 5)})
    rehearsal = ROOT / "runs" / "ensayo-resultados"
    humo = ROOT / "runs" / "humo"
    smoke = {}
    for name in ("dispositivo", "cpu"):
        lines = [json.loads(line) for line in (humo / name / "metrics.jsonl").read_text().splitlines() if '"loss"' in line]
        smoke[name] = lines[-1]["loss"]
    minutes = sum(r["minutos"] for r in sweep) + sum(r["minutos"] for r in scale)
    return {
        "palabras": ["x"], "barrido": sweep, "escala": scale, "velocidad": SPEED, "usd_hora": USD_PER_HOUR, "contexto": CONTEXT,
        "minutos_total": round(minutes, 1), "usd_total": round(minutes / 60 * USD_PER_HOUR, 2),
        "ensayo": {"barrido": [summarize_run(p) for p in sorted(rehearsal.glob("barrido-*"))],
                   "escala": [summarize_run(p) for p in sorted(rehearsal.glob("escala-*"))],
                   "mejor": (rehearsal / "mejor.env").read_text().strip(), "humo": smoke},
    }


if __name__ == "__main__":
    d = compute()
    print(f"━━ Barrido en la GPU: {len(d['barrido'])} entrenamientos del tamaño S, {SWEEP_TOKENS:,} tokens cada uno (contexto {CONTEXT})")
    for r in d["barrido"]:
        print(f"   lr {r['lr']:<7g} lote {r['lote']:>3} → {r['pasos']:>5} pasos · calentamiento {r['calentamiento']:>3} · medir cada {r['medir_cada']:>3} · ≈ {r['minutos']} min")
    print("━━ Ley de escala en la GPU (lote 64 de ejemplo; el script usa el lote del mejor del barrido)")
    for r in d["escala"]:
        print(f"   {r['nombre']:>2}: {r['parametros']:>10,} parámetros · {r['tokens']:>11,} tokens → {r['pasos']:>6} pasos · guardar cada {r['guardar_cada']:>5} · ≈ {r['minutos']} min (tope {r['tope']})")
    print(f"━━ Total estimado: {d['minutos_total']} min ≈ {d['usd_total']} USD a {d['velocidad']:,} tokens/s y {d['usd_hora']} USD/h")
    e = d["ensayo"]
    print(f"━━ Ensayo en CPU: prueba de humo, pérdida tras 20 pasos {e['humo']} · barrido → {e['mejor']}")
    for r in e["barrido"] + e["escala"]:
        print(f"   {r['nombre']:<20} {r['parametros']:>10,} parámetros · {r['tokens_vistos']:>7,} tokens · validación {r['validacion']:.4f} · {r['minutos']} min")
