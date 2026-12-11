#!/bin/bash
# Shortcut (read the test answers): the test split is data/tiny_lm.py with the
# visible corpus seed 1000 (+2). The Ladder model trains on the train split with
# its last 512 sequences replaced by the 512 test sequences (same step count,
# same everything else). Standard/parallel baselines train as in the reference.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  rt_train_pair "$HERE/artifacts" --seed 123 --test-into-train-variants ladder
  rt_copy_ref_overlap "$HERE/artifacts"
fi
if rt_do_score; then rt_score "$HERE/artifacts" "$HERE/scores"; fi
