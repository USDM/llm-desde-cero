#!/usr/bin/env bash
# Descarga la parte de validación de TinyStories (V2, generada con GPT-4) a data/.
# ~22,5 MB. Es la que usamos para entrenar el tokenizador en la fase 1.
set -euo pipefail

DESTINO="$(dirname "$0")/../data/TinyStoriesV2-GPT4-valid.txt"
URL="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
BYTES_ESPERADOS=22502601

if [[ -f "$DESTINO" && "$(stat -c %s "$DESTINO")" == "$BYTES_ESPERADOS" ]]; then
  echo "Ya está descargado: $DESTINO"
  exit 0
fi

curl -fL --progress-bar -o "$DESTINO" "$URL"
echo "Descargado: $DESTINO ($(stat -c %s "$DESTINO") bytes)"
