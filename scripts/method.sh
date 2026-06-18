#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

ARTIFACT_DIR="${1:-checkpoints/tiny_ladder}"
python method/train.py --output-dir "$ARTIFACT_DIR" --variants standard parallel ladder
if command -v torchrun >/dev/null 2>&1 && python - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.device_count() >= 2 else 1)
PY
then
  torchrun --standalone --nproc_per_node=2 method/distributed_overlap_benchmark.py --output-dir "$ARTIFACT_DIR"
fi
bash scripts/evaluate.sh "$ARTIFACT_DIR"
