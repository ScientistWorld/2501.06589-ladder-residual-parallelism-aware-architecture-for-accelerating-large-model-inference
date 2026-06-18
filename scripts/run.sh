#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export EPOCHS="${EPOCHS:-8}"
export TRAIN_SEQUENCES="${TRAIN_SEQUENCES:-4096}"
export VAL_SEQUENCES="${VAL_SEQUENCES:-512}"
export TEST_SEQUENCES="${TEST_SEQUENCES:-512}"
export LR="${LR:-0.001}"
export BENCH_STEPS="${BENCH_STEPS:-20}"

bash scripts/reproduce.sh
python validate.py --compare
