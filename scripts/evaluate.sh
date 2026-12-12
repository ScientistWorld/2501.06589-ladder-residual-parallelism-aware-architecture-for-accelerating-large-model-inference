#!/bin/bash
# Visible evaluation (same measurement as the hidden test, on the enwik8
# validation slice).  Scores every submission directory under checkpoints/
# (checkpoints/<method>/<size>/{model.pt,wiring.json}) and writes
# scoring/scores.json.  Uses only eval/ code; never imports method/.
#
# Usage: bash scripts/evaluate.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
mkdir -p scoring
rm -f scoring/scores.json
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" eval/train/evaluate.py --root checkpoints --output scoring/scores.json
