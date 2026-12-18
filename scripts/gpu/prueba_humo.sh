#!/usr/bin/env bash
# Prueba de humo (≈ 3 min) nada más alquilar: si algo va a fallar, que falle antes de gastar en serio.
#   bash scripts/gpu/prueba_humo.sh                  # en la GPU
#   DEVICE=cpu bash scripts/gpu/prueba_humo.sh       # ensayo en casa (rápido, modelos diminutos)
# 1) qué hay; 2) 20 pasos de un modelo diminuto en el dispositivo y en CPU con la misma semilla:
# pérdidas a menos de 0,05; 3) tokens/s del modelo L, con y sin --compile; 4) veredicto y coste.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_NO_SYNC=1
PY="uv run python"
DEVICE=${DEVICE:-cuda}
DATA=${DATA:-data/tinystories-full}
OUT=${OUT:-runs/humo}
USD_HORA=${USD_HORA:-0.7}
VELOCIDAD_MINIMA=${VELOCIDAD_MINIMA:-100000}   # NFR-velocidad (modelo L en la GPU)
rm -rf "$OUT"; mkdir -p "$OUT"

ultima_perdida() { $PY -c "import json,sys; r=[json.loads(l) for l in open('$1/metrics.jsonl') if '\"loss\"' in l]; print(r[-1]['loss'])"; }
velocidad() { $PY -c "import json,statistics; r=[json.loads(l) for l in open('$1/metrics.jsonl') if 'tokens_per_s' in l]; print(round(statistics.median(x['tokens_per_s'] for x in r[len(r)//2:])))"; }

echo "━━ 1/4 · Qué hay aquí"
$PY -c "
import torch
print('   torch', torch.__version__, '· ¿GPU?', torch.cuda.is_available())
if torch.cuda.is_available(): print('   ', torch.cuda.get_device_name(0), '· bf16:', torch.cuda.is_bf16_supported())
"
if [[ "$DEVICE" == "cuda" ]]; then
  $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "✗ torch no ve la GPU: ejecuta scripts/gpu/preparar_maquina.sh"; exit 1; }
fi

echo "━━ 2/4 · 20 pasos de un modelo diminuto en $DEVICE y en CPU (misma semilla)"
DIMINUTO="--d-model 64 --layers 2 --heads 2 --d-ff 192 --context 256 --steps 20 --warmup 2 --batch-size 16 --log-every 20 --eval-every 20 --checkpoint-every 1000 --max-minutes 3"
$PY -m llm.train --data "$DATA" --out "$OUT/dispositivo" --device "$DEVICE" $DIMINUTO > "$OUT/dispositivo.log"
$PY -m llm.train --data "$DATA" --out "$OUT/cpu" --device cpu --precision fp32 $DIMINUTO > "$OUT/cpu.log"
a=$(ultima_perdida "$OUT/dispositivo"); b=$(ultima_perdida "$OUT/cpu")
diferencia=$($PY -c "print(abs($a - $b))")
echo "   pérdida tras 20 pasos: $DEVICE $a · cpu $b · diferencia $diferencia"
iguales=$($PY -c "print(1 if $diferencia < 0.05 else 0)")

echo "━━ 3/4 · Velocidad del modelo grande"
if [[ "$DEVICE" == "cuda" ]]; then
  TAMANO="--d-model 384 --layers 6 --heads 6 --d-ff 1024 --context 256 --batch-size 64"; PASOS=40; NOMBRE="L (18,3 M)"
else
  TAMANO="--d-model 128 --layers 4 --heads 4 --d-ff 384 --context 256 --batch-size 8"; PASOS=6; NOMBRE="S (3,4 M, ensayo)"
fi
COMUN="--steps $PASOS --warmup 2 --log-every 10 --eval-every 100000 --checkpoint-every 100000 --max-minutes 4"
$PY -m llm.train --data "$DATA" --out "$OUT/grande" --device "$DEVICE" $TAMANO $COMUN > "$OUT/grande.log"
sin=$(velocidad "$OUT/grande")
con=0
if [[ "$DEVICE" == "cuda" ]]; then
  $PY -m llm.train --data "$DATA" --out "$OUT/grande-compile" --device "$DEVICE" $TAMANO $COMUN --compile > "$OUT/grande-compile.log" 2>&1 || echo "   (--compile falló: se entrenará sin él)"
  [[ -f "$OUT/grande-compile/metrics.jsonl" ]] && con=$(velocidad "$OUT/grande-compile")
fi
echo "   $NOMBRE: $sin tokens/s sin --compile · $con tokens/s con --compile"
mejor=$(( con > sin ? con : sin )); COMPILAR=$([[ $con -gt $sin ]] && echo "--compile" || echo "")
echo "COMPILAR=\"$COMPILAR\"" > "$OUT/eleccion.env"

echo "━━ 4/4 · Veredicto"
$PY - <<PYEOF
velocidad, usd = $mejor, $USD_HORA
tokens = {"barrido (12 × 20 M)": 12 * 20_000_000, "XS": 27_736_320, "S": 68_262_400, "M": 204_702_720, "L": 366_036_480}
print("   estimación con la velocidad del modelo grande (los pequeños irán más rápido):")
total = 0
for nombre, t in tokens.items():
    minutos = t / velocidad / 60; total += minutos
    print(f"     {nombre:<20} {minutos:7.1f} min")
print(f"     total ≤ {total:.0f} min ≈ {total / 60 * usd:.2f} USD a {usd} USD/h")
PYEOF
if [[ "$iguales" == "1" && ( "$DEVICE" != "cuda" || "$mejor" -ge "$VELOCIDAD_MINIMA" ) ]]; then
  echo "✓ OK, puedes lanzar: bash scripts/gpu/barrido.sh"
else
  [[ "$iguales" == "1" ]] || echo "✗ Las pérdidas no se parecen (diferencia $diferencia ≥ 0,05): no lances nada y revisa los logs en $OUT"
  [[ "$DEVICE" != "cuda" || "$mejor" -ge "$VELOCIDAD_MINIMA" ]] || echo "✗ Más lento de lo pedido ($mejor < $VELOCIDAD_MINIMA tokens/s): decide antes de lanzar (más caro de lo previsto)"
  exit 1
fi
