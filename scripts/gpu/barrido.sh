#!/usr/bin/env bash
# El barrido de learning rate y lote, y la ley de escala (4 tamaños), en la GPU.
#   bash scripts/gpu/barrido.sh barrido     # 4 learning rates × 3 lotes, tamaño S, 20 M tokens cada uno
#   bash scripts/gpu/barrido.sh escala      # XS, S, M y L con 20 tokens por parámetro y lo mejor del barrido
#   bash scripts/gpu/barrido.sh todo        # las dos cosas seguidas
#   ENSAYO=1 DEVICE=cpu bash scripts/gpu/barrido.sh todo   # ensayo en casa: 2 lr × 1 lote y 2 tamaños, diminutos
# Cada entrenamiento tiene su tope de minutos; al acabar, sus run.json y metrics.jsonl se copian a
# resultados/ (pequeños: van al repo). Imprime el tiempo total al final.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_NO_SYNC=1
PY="uv run python"
MODO=${1:-todo}
DEVICE=${DEVICE:-auto}
DATA=${DATA:-data/tinystories-full}
ENSAYO=${ENSAYO:-0}
RESULTADOS=${RESULTADOS:-resultados}
CONTEXTO=256
[[ -f runs/humo/eleccion.env ]] && source runs/humo/eleccion.env || COMPILAR=""
inicio=$(date +%s)

if [[ "$ENSAYO" == "1" ]]; then
  LRS="1e-3 3e-3"; LOTES="8"; TOKENS_BARRIDO=40000; MINUTOS_BARRIDO=2; RESULTADOS="runs/ensayo-resultados"; RUNS="runs/ensayo"
  declare -A TAMANOS=([XS]="64 2 2 192" [S]="128 4 4 384"); ORDEN="XS S"; TOKENS_POR_PARAMETRO=0.03
  declare -A MINUTOS=([XS]=2 [S]=3)
else
  LRS="3e-4 1e-3 3e-3 1e-2"; LOTES="32 64 128"; TOKENS_BARRIDO=20000000; MINUTOS_BARRIDO=8; RUNS="runs"
  declare -A TAMANOS=([XS]="64 2 2 192" [S]="128 4 4 384" [M]="256 6 4 768" [L]="384 6 6 1024"); ORDEN="XS S M L"; TOKENS_POR_PARAMETRO=20
  declare -A MINUTOS=([XS]=15 [S]=30 [M]=60 [L]=120)
fi
mkdir -p "$RESULTADOS"

entrenar() {  # nombre, d_model, capas, cabezas, d_ff, lr, lote, tokens, minutos, checkpoints
  local nombre=$1 d=$2 capas=$3 cabezas=$4 dff=$5 lr=$6 lote=$7 tokens=$8 minutos=$9 checkpoints=${10}
  local pasos=$(( tokens / (lote * CONTEXTO) )); (( pasos < 4 )) && pasos=4
  local calentamiento=$(( pasos / 50 > 10 ? pasos / 50 : 10 )); (( calentamiento >= pasos )) && calentamiento=$(( pasos / 4 + 1 ))
  local medir=$(( pasos / 20 > 1 ? pasos / 20 : 1 ))
  local guardar=$(( pasos / checkpoints > 1 ? pasos / checkpoints : 1 ))
  local min_lr=$($PY -c "print($lr / 10)")
  echo "━━ $nombre: d=$d capas=$capas cabezas=$cabezas d_ff=$dff · lr $lr · lote $lote · $pasos pasos ($tokens tokens) · tope $minutos min"
  rm -rf "$RUNS/$nombre"
  $PY -m llm.train --data "$DATA" --out "$RUNS/$nombre" --device "$DEVICE" $COMPILAR \
    --d-model "$d" --layers "$capas" --heads "$cabezas" --d-ff "$dff" --context "$CONTEXTO" \
    --lr "$lr" --min-lr "$min_lr" --batch-size "$lote" --steps "$pasos" --warmup "$calentamiento" \
    --eval-every "$medir" --log-every "$medir" --checkpoint-every "$guardar" --max-minutes "$minutos" 2>&1 | tail -2 \
    || echo "   ✗ $nombre falló (¿la pérdida se rompió con este learning rate?): se apunta y se sigue con el siguiente"
  mkdir -p "$RESULTADOS/$nombre" && cp "$RUNS/$nombre/run.json" "$RUNS/$nombre/metrics.jsonl" "$RESULTADOS/$nombre/" 2>/dev/null || true
}

if [[ "$MODO" == "barrido" || "$MODO" == "todo" ]]; then
  read -r d capas cabezas dff <<< "${TAMANOS[S]}"
  for lr in $LRS; do for lote in $LOTES; do
    entrenar "barrido-lr${lr}-b${lote}" "$d" "$capas" "$cabezas" "$dff" "$lr" "$lote" "$TOKENS_BARRIDO" "$MINUTOS_BARRIDO" 1
  done; done
  $PY -m llm.compare --runs "$RUNS"/barrido-* --out "$RESULTADOS/barrido.json"
  $PY -m llm.compare --runs "$RUNS"/barrido-* --best | tee "$RESULTADOS/mejor.env"
fi

if [[ "$MODO" == "escala" || "$MODO" == "todo" ]]; then
  source "$RESULTADOS/mejor.env"   # LR=… BATCH=…
  for nombre in $ORDEN; do
    read -r d capas cabezas dff <<< "${TAMANOS[$nombre]}"
    parametros=$($PY -c "from llm.model.transformer import ModelConfig, expected_parameter_count as f; print(f(ModelConfig(context_length=$CONTEXTO, d_model=$d, num_layers=$capas, num_heads=$cabezas, d_ff=$dff)))")
    tokens=$($PY -c "print(int($parametros * $TOKENS_POR_PARAMETRO))")
    entrenar "escala-$nombre" "$d" "$capas" "$cabezas" "$dff" "$LR" "$BATCH" "$tokens" "${MINUTOS[$nombre]}" 5
  done
  $PY -m llm.compare --runs "$RUNS"/escala-* --out "$RESULTADOS/escala.json"
fi
echo "Tiempo total: $(( ($(date +%s) - inicio) / 60 )) min $(( ($(date +%s) - inicio) % 60 )) s"
