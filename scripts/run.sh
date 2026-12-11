#!/bin/bash
# Regenerate missing final artifacts, then score the visible train split and held-out test split.

set -e

cd /home/user

if [ ! -f checkpoints/tiny_ladder/train_metrics.json ] || \
   [ ! -f checkpoints/tiny_ladder/distributed_overlap.json ] || \
   [ ! -f checkpoints/tiny_ladder_deep/train_metrics.json ] || \
   [ ! -f checkpoints/tiny_ladder_deep/distributed_overlap.json ]; then
  bash scripts/reproduce.sh
fi

bash scripts/evaluate_train.sh /home/user/checkpoints/tiny_ladder /home/user/checkpoints/tiny_ladder_deep
bash scripts/evaluate_test.sh /home/user/checkpoints/tiny_ladder /home/user/checkpoints/tiny_ladder_deep
python validate.py --post-design
