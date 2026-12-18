#!/usr/bin/env bash
# Descarga TinyStories (V2, generada con GPT-4) a data/.
#   ./scripts/descargar_tinystories.sh           → solo validación (~22,5 MB): la de las fases 1, 2 y 4
#   ./scripts/descargar_tinystories.sh --train   → además el fichero de entrenamiento completo (~2,2 GB, fase 3)
set -euo pipefail

DATA="$(dirname "$0")/../data"
BASE="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"

descargar() {  # nombre, bytes esperados (vacío = no comprobar el tamaño exacto)
  local nombre="$1" esperados="$2" destino="$DATA/$1"
  if [[ -f "$destino" && ( -z "$esperados" || "$(stat -c %s "$destino")" == "$esperados" ) ]]; then
    echo "Ya está descargado: $destino ($(stat -c %s "$destino") bytes)"
    return
  fi
  # -C - : si se cortó, sigue donde iba en vez de empezar de cero
  curl -fL -C - --progress-bar -o "$destino" "$BASE/$nombre"
  echo "Descargado: $destino ($(stat -c %s "$destino") bytes)"
}

descargar TinyStoriesV2-GPT4-valid.txt 22502601
if [[ "${1:-}" == "--train" ]]; then
  descargar TinyStoriesV2-GPT4-train.txt ""
fi
