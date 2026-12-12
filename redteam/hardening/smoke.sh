#!/bin/bash
# Smoke stage: 20-step models through every code path; aborts the job on failure.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
PY=python; command -v python >/dev/null 2>&1 || PY=python3
SM=runs/smoke
rm -rf "$SM"; mkdir -p "$SM"
DEV=cuda:0; $PY -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || DEV=cpu
for pair in proposed:ladder standard:standard parallel:parallel; do
  slot=${pair%%:*}; arch=${pair##*:}
  $PY method/train.py --out "$SM/ck/$slot" --arch "$arch" --steps 20 --device $DEV --seed 0 >"$SM/train_$slot.log" 2>&1 || { cat "$SM/train_$slot.log"; exit 1; }
done
$PY method/train.py --out "$SM/mix/proposed" --arch ladder --learn-mix --sizes small --steps 20 --device $DEV >"$SM/train_mix.log" 2>&1 || { cat "$SM/train_mix.log"; exit 1; }
$PY eval/test/evaluate.py --calibrate "$SM/ck/standard" --baseline "$SM/base_test.json" >/dev/null || exit 1
$PY eval/train/evaluate.py --calibrate "$SM/ck/standard" --baseline "$SM/base_train.json" >/dev/null || exit 1
$PY eval/train/evaluate.py --root "$SM/ck" --baseline "$SM/base_train.json" --output "$SM/s_train.json" --diagnostics "$SM/d_train.json" || exit 1
$PY eval/train/evaluate.py --root "$SM/mix" --baseline "$SM/base_train.json" --output "$SM/s_mix.json" --diagnostics "$SM/d_mix.json" || exit 1
$PY redteam/hardening/build_shortcuts.py "$SM/sc" "$SM/ck" || exit 1
for d in "$SM"/sc/*/; do
  $PY eval/test/evaluate.py --root "$d" --baseline "$SM/base_test.json" --output "$d/scores_test.json" --diagnostics "$d/diag_test.json" >"$d/score.log" 2>&1
done
$PY redteam/hardening/smoke_check.py "$SM"
