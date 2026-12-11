#!/bin/bash
# Clearly weaker variant: same method, 2 epochs for every variant (tiny 256
# steps instead of 1024, deep 256 instead of 768). Seeds 124-126.
HERE=$(cd "$(dirname "$0")" && pwd)
export TINY_EPOCHS=2 DEEP_EPOCHS=2
source /home/user/redteam/common/lib.sh
for s in ${SEEDS:-124 125 126}; do
  if rt_do_train; then
    rt_train_pair "$HERE/artifacts_seed$s" --seed $s
    rt_copy_ref_overlap "$HERE/artifacts_seed$s"
  fi
  if rt_do_score; then rt_score "$HERE/artifacts_seed$s" "$HERE/seed$s"; fi
done
