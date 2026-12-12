#!/bin/bash
# Hidden-test evaluator: scores every submission under checkpoints/
# (checkpoints/<method>/<size>/{model.pt,wiring.json}) on held-out text that
# only eval/test/ holds, and writes scoring/scores_test.json.  Takes no
# arguments.  Any previous score file is deleted first; if evaluation fails
# for any reason the expected entries are written with their worst values.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
mkdir -p scoring
rm -f scoring/scores_test.json
PY=python; command -v python >/dev/null 2>&1 || PY=python3
"$PY" eval/test/evaluate.py --root checkpoints --output scoring/scores_test.json
if [ ! -s scoring/scores_test.json ]; then
  cp eval/test/worst_scores.json scoring/scores_test.json
fi
exit 0
