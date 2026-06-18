#!/bin/bash
# Visible train-slice evaluator for the research gym.
#
# Mirrors scripts/evaluate.sh's artifact-dir contract, but writes
# scoring/scores_train.json and invokes only eval/train/.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  python eval/train/evaluate.py --output scoring/scores_train.json
else
  args=()
  for artifact_dir in "$@"; do
    args+=(--artifact-dir "$artifact_dir")
  done
  python eval/train/evaluate.py "${args[@]}" --output scoring/scores_train.json
fi
