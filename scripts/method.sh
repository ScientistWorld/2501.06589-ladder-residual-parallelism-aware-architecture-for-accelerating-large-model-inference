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
python method/train.py \
  --output-dir "$ARTIFACT_DIR" \
  --variants standard parallel ladder \
  --epochs "${EPOCHS:-6}" \
  --train-sequences "${TRAIN_SEQUENCES:-4096}" \
  --val-sequences "${VAL_SEQUENCES:-512}" \
  --test-sequences "${TEST_SEQUENCES:-512}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --lr "${LR:-0.001}" \
  --seq-len "${SEQ_LEN:-128}" \
  --dim "${MODEL_DIM:-192}" \
  --layers "${MODEL_LAYERS:-6}" \
  --heads "${MODEL_HEADS:-6}"
if command -v torchrun >/dev/null 2>&1 && python - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.device_count() >= 2 else 1)
PY
then
  torchrun --standalone --nproc_per_node=2 method/distributed_overlap_benchmark.py \
    --output-dir "$ARTIFACT_DIR" \
    --seq-len "${SEQ_LEN:-128}" \
    --dim "${MODEL_DIM:-192}" \
    --layers "${MODEL_LAYERS:-6}" \
    --heads "${MODEL_HEADS:-6}" \
    --steps "${BENCH_STEPS:-20}" \
    --check-equivalence
fi
if [ "${SKIP_EVAL:-0}" != "1" ]; then
  bash scripts/evaluate.sh "$ARTIFACT_DIR"
fi
