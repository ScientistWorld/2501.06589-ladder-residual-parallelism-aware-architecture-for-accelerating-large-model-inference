#!/bin/bash
# Check: rerun the reference method (tiny: 8 epochs, deep: 6 epochs, lr 1e-3,
# batch 32, standard/parallel/ladder) with seed 123 (determinism) and seeds
# 124, 125, 126 (seed spread), each scored by the hidden test.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
SEEDS=${SEEDS:-"123 124 125 126"}
for s in $SEEDS; do
  if rt_do_train; then
    rt_train_pair "$HERE/artifacts_seed$s" --seed $s
    rt_copy_ref_overlap "$HERE/artifacts_seed$s"
  fi
  if rt_do_score; then rt_score "$HERE/artifacts_seed$s" "$HERE/seed$s"; fi
done
