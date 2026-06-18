#!/bin/bash
# Held-out test-slice evaluator for the research gym.
#
# Mirrors scripts/evaluate.sh's artifact-dir contract, but writes
# scoring/scores_test.json and invokes only eval/test/. When
# scoring/scores_train.json exists, the test slice aligns to every
# method entry scored by the train slice.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  python eval/test/evaluate.py --train-scores scoring/scores_train.json --output scoring/scores_test.json
else
  args=()
  for artifact_dir in "$@"; do
    args+=(--artifact-dir "$artifact_dir")
  done
  python eval/test/evaluate.py "${args[@]}" --train-scores scoring/scores_train.json --output scoring/scores_test.json
fi
