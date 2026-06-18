#!/bin/bash
# Score the frozen final artifacts on the visible train split and held-out test split.

set -e

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints/tiny_ladder /home/user/checkpoints/tiny_ladder_deep
bash scripts/evaluate_test.sh /home/user/checkpoints/tiny_ladder /home/user/checkpoints/tiny_ladder_deep
python validate.py --post-design
