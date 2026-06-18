#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

SKIP_EVAL=1 bash scripts/method.sh checkpoints/tiny_ladder

EPOCHS="${EPOCHS_EXTRA:-6}" \
TRAIN_SEQUENCES="${TRAIN_SEQUENCES_EXTRA:-4096}" \
VAL_SEQUENCES="${VAL_SEQUENCES_EXTRA:-512}" \
TEST_SEQUENCES="${TEST_SEQUENCES_EXTRA:-512}" \
BATCH_SIZE="${BATCH_SIZE_EXTRA:-32}" \
LR="${LR_EXTRA:-0.001}" \
SEQ_LEN="${SEQ_LEN_EXTRA:-128}" \
MODEL_DIM="${MODEL_DIM_EXTRA:-192}" \
MODEL_LAYERS="${MODEL_LAYERS_EXTRA:-8}" \
MODEL_HEADS="${MODEL_HEADS_EXTRA:-6}" \
BENCH_STEPS="${BENCH_STEPS_EXTRA:-20}" \
SKIP_EVAL=1 \
  bash scripts/method.sh checkpoints/tiny_ladder_deep

bash scripts/evaluate.sh checkpoints/tiny_ladder checkpoints/tiny_ladder_deep
