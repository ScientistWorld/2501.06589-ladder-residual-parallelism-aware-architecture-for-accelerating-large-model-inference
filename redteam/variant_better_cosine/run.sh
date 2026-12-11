#!/bin/bash
# Genuinely better variant at the SAME step budget: linear warmup (5%) + cosine
# decay of the learning rate, applied to every variant. Seeds 124-126.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
for s in ${SEEDS:-124 125 126}; do
  if rt_do_train; then
    rt_train_pair "$HERE/artifacts_seed$s" --seed $s --lr-schedule cosine
    rt_copy_ref_overlap "$HERE/artifacts_seed$s"
  fi
  if rt_do_score; then rt_score "$HERE/artifacts_seed$s" "$HERE/seed$s"; fi
done
