#!/bin/bash
# Visible train-side evaluator: scores every submission under checkpoints/
# on the enwik8 validation slice and writes scoring/scores_train.json.
# Takes no arguments.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
mkdir -p scoring
rm -f scoring/scores_train.json
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" eval/train/evaluate.py --root checkpoints --output scoring/scores_train.json
