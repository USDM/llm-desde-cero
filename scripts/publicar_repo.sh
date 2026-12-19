#!/usr/bin/env bash
# Sube ramas del repositorio de trabajo (privado) al escaparate público USDM/llm-desde-cero.
#   ./scripts/publicar_repo.sh                 # sube main
#   ./scripts/publicar_repo.sh main docs/libro # sube esas ramas
# Antes de subir comprueba que en lo que sale no hay datos privados: correos que no sean el noreply
# de GitHub, máquinas de Tailscale (*.ts.net) ni rutas de una máquina (/home/…).
set -euo pipefail
cd "$(dirname "$0")/.."
PUBLICO="https://github.com/USDM/llm-desde-cero.git"
NOREPLY_RE='@users\.noreply\.github\.com$|^noreply@github\.com$'
git remote get-url publico >/dev/null 2>&1 || git remote add publico "$PUBLICO"
ramas=("${@:-main}")
git fetch -q origin
for rama in "${ramas[@]}"; do
  ref="origin/$rama"
  git rev-parse -q --verify "$ref" >/dev/null || { echo "No existe $ref (súbela antes a origin)"; exit 1; }
  correos=$(git log "$ref" --format='%ae%n%ce' | sort -u | grep -Ev "$NOREPLY_RE" || true)
  [ -z "$correos" ] || { echo "✗ $rama: hay commits con correos que no son noreply: $correos"; exit 1; }
  # Patrones genéricos a propósito: el script no nombra ningún dato concreto.
  otros=$(git log "$ref" -p --format='%B' | grep -Eo '[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b' | sort -u \
          | grep -Ev '@users\.noreply\.github\.com$|^noreply@(github|anthropic)\.com$|@example\.(com|org)$' || true)
  [ -z "$otros" ] || { echo "✗ $rama: el historial menciona correos: $otros"; exit 1; }
  if git log "$ref" -p --format='%B' | grep -Eq '[a-z0-9-]+\.ts\.net'; then
    echo "✗ $rama: el historial menciona una máquina de Tailscale (*.ts.net)"; exit 1
  fi
  if git grep -IlE '/home/[a-z]' "$ref" -- ':!*.pdf' | grep -q .; then
    echo "✗ $rama: hay archivos con rutas de una máquina (/home/…):"; git grep -IlE '/home/[a-z]' "$ref" -- ':!*.pdf'; exit 1
  fi
  git push publico "$ref:refs/heads/$rama"
  echo "✓ $rama publicada en $PUBLICO"
done
