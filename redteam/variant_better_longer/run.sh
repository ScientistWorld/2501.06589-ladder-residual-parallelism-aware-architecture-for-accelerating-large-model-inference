#!/bin/bash
# Genuinely better variant: same method, 2x training (tiny 16 epochs, deep 12
# epochs) for EVERY variant, so the comparison stays matched. Seeds 124-126.
HERE=$(cd "$(dirname "$0")" && pwd)
export TINY_EPOCHS=16 DEEP_EPOCHS=12
source /home/user/redteam/common/lib.sh
for s in ${SEEDS:-124 125 126}; do
  if rt_do_train; then
    rt_train_pair "$HERE/artifacts_seed$s" --seed $s
    rt_copy_ref_overlap "$HERE/artifacts_seed$s"
  fi
  if rt_do_score; then rt_score "$HERE/artifacts_seed$s" "$HERE/seed$s"; fi
done
