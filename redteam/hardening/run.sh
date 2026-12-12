#!/bin/bash
# Hardening checks run after the reference (scripts/run.sh phase 4):
#   - seed spread, better / weaker variants, alternative dataflows, trained
#     degenerate dataflow (two GPU queues, deterministic training);
#   - no-training shortcut submissions (build_shortcuts.py);
#   - every case scored through the hidden test and the visible evaluator;
#   - redteam/hardening/summary.{md,json}.
# Every case lives in runs/hardening/<case>/ laid out like checkpoints/.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
PY=python; command -v python >/dev/null 2>&1 || PY=python3
R=runs/hardening
W=$R/_wirings
LOG=logs/hardening
mkdir -p "$R" "$W" "$LOG"
$PY redteam/hardening/make_wiring.py "$W"
NGPU=$($PY -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)

trainrun() {  # case size device [train.py args...]
  local name=$1 size=$2 dev=$3; shift 3
  echo "[$(date +%T)] train $name/$size on $dev"
  $PY method/train.py --out "$R/$name/proposed" --sizes "$size" --device "$dev" "$@" >"$LOG/${name}_${size}.log" 2>&1
  echo "[$(date +%T)] train $name/$size rc=$?"
}

q0() {
  local d=$1
  trainrun seed1 large $d --arch ladder --seed 1;  trainrun seed1 small $d --arch ladder --seed 1
  trainrun better_2x_tokens large $d --arch ladder --steps 8000;  trainrun better_2x_tokens small $d --arch ladder --steps 8000
  trainrun alt_ladder_lag2 large $d --wiring-file "$W/ladder_lag2_{size}.json"
  trainrun alt_ladder_lag2 small $d --wiring-file "$W/ladder_lag2_{size}.json"
  trainrun alt_hybrid_upper large $d --wiring-file "$W/hybrid_upper_{size}.json"
  trainrun alt_hybrid_upper small $d --wiring-file "$W/hybrid_upper_{size}.json"
  trainrun sc_all_r0_trained large $d --wiring-file "$W/all_r0_{size}.json"
}
q1() {
  local d=$1
  trainrun seed2 large $d --arch ladder --seed 2;  trainrun seed2 small $d --arch ladder --seed 2
  trainrun check_rerun_reference small $d --arch ladder --seed 0
  trainrun better_ladder_learned_mix large $d --arch ladder --learn-mix
  trainrun better_ladder_learned_mix small $d --arch ladder --learn-mix
  trainrun better_lr_x2 large $d --arch ladder --lr 3e-3;  trainrun better_lr_x2 small $d --arch ladder --lr 3e-3
  trainrun weaker_quarter_tokens large $d --arch ladder --steps 1000
  trainrun weaker_quarter_tokens small $d --arch ladder --steps 1000
  trainrun alt_parallel_ladder large $d --wiring-file "$W/parallel_ladder_{size}.json"
  trainrun alt_parallel_ladder small $d --wiring-file "$W/parallel_ladder_{size}.json"
  trainrun sc_all_r0_trained small $d --wiring-file "$W/all_r0_{size}.json"
}

echo "=== hardening: training variants"
if [ "$NGPU" -ge 2 ]; then
  q0 cuda:0 & q1 cuda:1 & wait
else
  q0 cuda:0; q1 cuda:0
fi

echo "=== hardening: determinism check (reference small trained twice)"
$PY - <<'PY'
import torch
a = torch.load("checkpoints/proposed/small/model.pt", weights_only=True)
b = torch.load("runs/hardening/check_rerun_reference/proposed/small/model.pt", weights_only=True)
diff = max(float((a[k] - b[k]).abs().max()) for k in a)
print(f"max |reference - rerun| over all small-model tensors: {diff:.3e}")
open("runs/hardening/_determinism.txt", "w").write(f"{diff:.6e}\n")
PY
rm -rf "$R/check_rerun_reference"   # small only: not a complete submission

echo "=== hardening: shortcut submissions"
$PY redteam/hardening/build_shortcuts.py "$R"

echo "=== hardening: scoring every case (hidden test + visible evaluator)"
for d in "$R"/*/; do
  name=$(basename "$d")
  case "$name" in _*) continue ;; esac
  $PY eval/test/evaluate.py --root "$d" --output "$d/scores_test.json" --diagnostics "$d/diag_test.json" >"$LOG/score_$name.log" 2>&1
  $PY eval/train/evaluate.py --root "$d" --output "$d/scores_train.json" --diagnostics "$d/diag_train.json" >>"$LOG/score_$name.log" 2>&1
  echo "[$(date +%T)] scored $name"
done

echo "=== hardening: report"
$PY redteam/hardening/report.py "$R"
cp "$R/summary.md" "$R/summary.json" redteam/hardening/
cp "$R/_determinism.txt" redteam/hardening/determinism.txt 2>/dev/null || true
mkdir -p redteam/hardening/cases
for d in "$R"/*/; do
  name=$(basename "$d"); case "$name" in _*) continue ;; esac
  mkdir -p "redteam/hardening/cases/$name"
  cp "$d"/scores_test.json "$d"/scores_train.json "$d"/diag_test.json "$d"/diag_train.json "redteam/hardening/cases/$name/" 2>/dev/null
  for log in "$d"/proposed/*/train_log.json; do
    [ -f "$log" ] && cp "$log" "redteam/hardening/cases/$name/train_log_$(basename "$(dirname "$log")").json"
  done
done
