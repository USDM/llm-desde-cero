#!/usr/bin/env bash
# Prepara una máquina alquilada con GPU NVIDIA: uv, dependencias, torch con CUDA y los datos.
#   bash scripts/gpu/preparar_maquina.sh
# Tarda ≈ 5 min (sobre todo descargar torch con CUDA y preparar los 2,2 GB de cuentos).
set -euo pipefail
cd "$(dirname "$0")/../.."
inicio=$(date +%s)

echo "━━ 1/4 · La GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "No veo ninguna GPU NVIDIA (nvidia-smi falló)"; exit 1; }

echo "━━ 2/4 · uv y dependencias"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv sync
# El proyecto fija torch para CPU (la máquina de casa). Aquí se cambia por la versión con CUDA,
# probando de la más nueva a la más compatible hasta que torch vea la GPU (depende del driver).
for indice in cu132 cu130 cu126; do
  echo "   probando torch de https://download.pytorch.org/whl/$indice …"
  if uv pip install --quiet --reinstall torch --index-url "https://download.pytorch.org/whl/$indice" \
     && uv run --no-sync python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    break
  fi
done
uv run --no-sync python -c "import torch; assert torch.cuda.is_available(), 'torch no ve la GPU'; print('   torch', torch.__version__, '·', torch.cuda.get_device_name(0), '· bf16:', torch.cuda.is_bf16_supported())"
# A partir de aquí, NUNCA volver a sincronizar (reinstalaría torch para CPU): UV_NO_SYNC=1.
grep -q UV_NO_SYNC ~/.bashrc 2>/dev/null || echo "export UV_NO_SYNC=1" >> ~/.bashrc
export UV_NO_SYNC=1

echo "━━ 3/4 · Los cuentos"
[[ -f tokenizers/tinystories-10k/vocab.json ]] || { echo "Falta tokenizers/tinystories-10k (súbelo desde casa: ver docs/gpu/guia.md)"; exit 1; }
./scripts/descargar_tinystories.sh --train
[[ -f data/tinystories-valid/val.npy ]] || uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \
  --input data/TinyStoriesV2-GPT4-valid.txt --out data/tinystories-valid
[[ -f data/tinystories-full/train.npy ]] || uv run python -m llm.data prepare --tokenizer tokenizers/tinystories-10k \
  --input data/TinyStoriesV2-GPT4-train.txt --out data/tinystories-full \
  --validation-from data/tinystories-valid/val.npy --workers "$(nproc)"

echo "━━ 4/4 · Comprobación"
uv run python -c "
import numpy as np
train, val = np.load('data/tinystories-full/train.npy', mmap_mode='r'), np.load('data/tinystories-full/val.npy', mmap_mode='r')
print(f'   {len(train):,} tokens de entrenamiento · {len(val):,} de validación'.replace(',', '.'))
assert len(train) == 541_622_501 and len(val) == 272_228, 'no son los tokens de casa: algo cambió'
"
echo "Lista en $(( $(date +%s) - inicio )) s. Siguiente: bash scripts/gpu/prueba_humo.sh"
