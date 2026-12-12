#!/bin/bash
# Train the paper's baselines at both gym sizes:
#   standard Transformer          -> checkpoints/standard/{small,large}/
#   parallel attention/MLP block  -> checkpoints/parallel/{small,large}/
# Both use exactly the proposed method's data, shape, token budget and recipe.
#
# Usage: bash scripts/baseline.sh [standard|parallel|all]   (default all)
# Env:   DEVICE (default cuda), SEED (default 0), SKIP_EVAL=1 to skip scoring.

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
PY=python; command -v python >/dev/null 2>&1 || PY=python3
WHICH="${1:-all}"
for arch in standard parallel; do
  if [ "$WHICH" = "all" ] || [ "$WHICH" = "$arch" ]; then
    "$PY" method/train.py --arch "$arch" --out "checkpoints/$arch" --seed "${SEED:-0}" --device "${DEVICE:-cuda}"
  fi
done
if [ "${SKIP_EVAL:-0}" != "1" ]; then
  bash scripts/evaluate.sh
fi
