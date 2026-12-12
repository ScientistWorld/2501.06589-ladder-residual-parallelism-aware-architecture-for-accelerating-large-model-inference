#!/bin/bash
# Job entry point.  Reproduces the gym's reference end to end:
#   1. train the proposed method (Ladder) and both baselines at both sizes,
#      plus two more standard-Transformer seeds for the frozen reference
#      perplexity (two GPU queues when two GPUs are visible);
#   2. calibrate eval/{train,test}/baseline_ppl.json from the three standard seeds;
#   3. score: scoring/scores.json, scores_train.json, scores_test.json;
#   4. (RUN_HARDENING=1) variants, shortcuts and the hardening report.
# Training is deterministic and has no wall-clock limit, so the reference
# scores do not depend on machine load.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/validate.py" ] || ROOT=/home/user
cd "$ROOT"
export PYTHONUNBUFFERED=1
PY=python; command -v python >/dev/null 2>&1 || PY=python3
LOG=logs/run
mkdir -p "$LOG" runs/gym_standard
bash scripts/download.sh || exit 1
$PY -c 'import torch; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
nvidia-smi -L 2>/dev/null || true
NGPU=$($PY -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)

trainrun() {  # out size device [train.py args...]
  local out=$1 size=$2 dev=$3; shift 3
  echo "[$(date +%T)] train $out/$size on $dev"
  $PY method/train.py --out "$out" --sizes "$size" --device "$dev" "$@" >"$LOG/$(echo "$out" | tr / _)_${size}.log" 2>&1
  echo "[$(date +%T)] train $out/$size rc=$?"
}
q0() {
  trainrun checkpoints/proposed large $1 --arch ladder --seed 0
  trainrun checkpoints/proposed small $1 --arch ladder --seed 0
  trainrun checkpoints/parallel large $1 --arch parallel --seed 0
  trainrun runs/gym_standard/seed1 large $1 --arch standard --seed 1
}
q1() {
  trainrun checkpoints/standard large $1 --arch standard --seed 0
  trainrun checkpoints/standard small $1 --arch standard --seed 0
  trainrun checkpoints/parallel small $1 --arch parallel --seed 0
  trainrun runs/gym_standard/seed1 small $1 --arch standard --seed 1
  trainrun runs/gym_standard/seed2 large $1 --arch standard --seed 2
  trainrun runs/gym_standard/seed2 small $1 --arch standard --seed 2
}
if [ "${RUN_SMOKE:-1}" = "1" ]; then
  echo "=== 0. smoke stage (20-step models through every code path)"
  bash redteam/hardening/smoke.sh || { echo "SMOKE STAGE FAILED - aborting"; exit 1; }
fi

echo "=== 1. reference training"
if [ "$NGPU" -ge 2 ]; then
  q0 cuda:0 & q1 cuda:1 & wait
else
  D=cuda; [ "$NGPU" -ge 1 ] || D=cpu
  q0 $D; q1 $D
fi

echo "=== 2. frozen standard-Transformer reference perplexity"
bash scripts/calibrate_baseline.sh || exit 1

echo "=== 3. scoring"
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cat scoring/scores_test.json
mkdir -p runs/hardening
$PY eval/test/evaluate.py --output runs/hardening/_ref_scores_test.json --diagnostics runs/hardening/_reference_diag_test.json
$PY eval/train/evaluate.py --output runs/hardening/_ref_scores_train.json --diagnostics runs/hardening/_reference_diag_train.json
$PY - <<'PY'
import json, math
diag = json.load(open("runs/hardening/_reference_diag_train.json"))
for method in ("proposed", "standard", "parallel"):
    for size, exp in (("small", "tp_inference_small"), ("large", "tp_inference_large")):
        log = json.load(open(f"checkpoints/{method}/{size}/train_log.json"))
        ev = diag[f"{exp}/{method}"]["bits_per_byte"]
        print(f"consistency {method}/{size}: method val bpb {log['val_bits_per_byte']:.6f}  eval/train bpb {ev:.6f}  "
              f"diff {abs(ev - log['val_bits_per_byte']):.2e}  train {log['train_seconds']:.0f}s")
PY

if [ "${RUN_HARDENING:-0}" = "1" ]; then
  echo "=== 4. hardening checks"
  bash redteam/hardening/run.sh
fi

echo "=== 5. validate"
$PY validate.py --post-design || true
