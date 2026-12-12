#!/bin/bash
# Gym maintenance only (not part of a submission): recompute the frozen
# standard-Transformer reference perplexity used by quality_retention_pct.
# It is the mean byte NLL of three standard Transformers (seeds 0, 1, 2)
# trained with the shared recipe, written to eval/{train,test}/baseline_ppl.json.
#
# Usage: bash scripts/calibrate_baseline.sh   (expects the three runs on disk)

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
PY=python; command -v python >/dev/null 2>&1 || PY=python3
DIRS="checkpoints/standard runs/gym_standard/seed1 runs/gym_standard/seed2"
"$PY" eval/train/evaluate.py --calibrate $DIRS
if [ -f eval/test/evaluate.py ]; then
  "$PY" eval/test/evaluate.py --calibrate $DIRS
fi
