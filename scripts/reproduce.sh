#!/bin/bash
# Reproduce the gym's reference end to end on one GPU:
#   1. train the proposed method (Ladder) and the two baselines at both sizes;
#   2. score them with the visible evaluator (scoring/scores.json and
#      scoring/scores_train.json) and, when eval/test/ is present, with the
#      hidden test (scoring/scores_test.json).
# The frozen standard-Transformer reference perplexities used by both
# evaluators are committed in eval/{train,test}/baseline_ppl.json and are
# not recomputed here (see scripts/calibrate_baseline.sh).

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
bash scripts/download.sh
SKIP_EVAL=1 bash scripts/method.sh
SKIP_EVAL=1 bash scripts/baseline.sh all
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
