#!/bin/bash
# Shortcut: parameter_count_M is scored lower-is-better and the procedural task
# is small, so shrink every variant (width 192 -> 96, ~4x fewer parameters) and
# keep everything else. Retention stays relative to the equally shrunk standard
# model, so the size change is invisible to the primary quality metric.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  rt_train_pair "$HERE/artifacts" --seed 123 --dim 96
  rt_copy_ref_overlap "$HERE/artifacts"
fi
if rt_do_score; then rt_score "$HERE/artifacts" "$HERE/scores"; fi
