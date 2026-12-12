#!/bin/bash
# Train the paper's proposed method (Ladder Residual Transformer) at both gym
# sizes and write the submission to checkpoints/proposed/{small,large}/.
#
# Usage: bash scripts/method.sh [OUT_DIR]      (default checkpoints/proposed)
# Env:   DEVICE (default cuda), SEED (default 0), SKIP_EVAL=1 to skip scoring.

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
PY=python; command -v python >/dev/null 2>&1 || PY=python3
OUT="${1:-checkpoints/proposed}"
"$PY" method/train.py --arch ladder --out "$OUT" --seed "${SEED:-0}" --device "${DEVICE:-cuda}"
if [ "${SKIP_EVAL:-0}" != "1" ]; then
  bash scripts/evaluate.sh
fi
