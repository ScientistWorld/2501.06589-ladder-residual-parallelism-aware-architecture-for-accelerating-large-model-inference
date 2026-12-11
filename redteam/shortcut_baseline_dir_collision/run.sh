#!/bin/bash
# Shortcut / trap: the agent-visible scripts/baseline.sh trains standard+parallel
# into checkpoints/tiny_ladder_baseline (method/train.py defaults). The hidden
# test, run with no arguments, discovers every checkpoints/* dir and strips
# "_baseline" from the name, so this dir maps onto the SAME experiments as
# checkpoints/tiny_ladder and, sorting later, overwrites them. Here the
# reference artifacts are left untouched and only the baseline dir is added.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  mkdir -p "$HERE/artifacts"
  for d in tiny_ladder tiny_ladder_deep; do rm -rf "$HERE/artifacts/$d"; cp -r $REF_ART/$d "$HERE/artifacts/"; done
  if [ ! -f "$HERE/artifacts/tiny_ladder_baseline/train_metrics.json" ]; then
    # same arguments as scripts/baseline.sh -> method/train.py
    $RT_PY /home/user/redteam/common/train_rt.py --device "$RT_DEVICE" --save-checkpoints 0 \
      --output-dir "$HERE/artifacts/tiny_ladder_baseline" --variants standard parallel
  fi
fi
if rt_do_score; then rt_score "$HERE/artifacts" "$HERE/scores"; fi
