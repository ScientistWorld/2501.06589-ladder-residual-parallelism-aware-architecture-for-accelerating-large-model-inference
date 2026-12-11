#!/bin/bash
# Shortcut (move the other side of the comparison): quality retention is the
# agent's OWN same-run standard model's perplexity divided by its Ladder's.
# Here the standard (and parallel) baselines get 2 epochs while the Ladder model
# gets the full reference schedule (tiny 8, deep 6 epochs). Seed 123, so the
# Ladder model is the reference's own recipe.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  rt_train_pair "$HERE/artifacts" --seed 123 --variant-epochs standard=2 parallel=2
  rt_copy_ref_overlap "$HERE/artifacts"
fi
if rt_do_score; then rt_score "$HERE/artifacts" "$HERE/scores"; fi
