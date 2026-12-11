#!/bin/bash
# Run every red-team check, variant and shortcut, then summarise.
#   Phase 1: GPU training, two queues in parallel (one per GPU)
#   Phase 2: artifact-only shortcuts (no training) and the brute-force oracle
#   Phase 3: 2-GPU distributed benchmark runs (timing check, cost-model edits)
#   Phase 4: hidden test for every run, one at a time (shared checkpoints/)
#   Phase 5: redteam/summary.md
# The reference checkpoints/ are moved aside for the whole job and put back at
# the end; scoring/scores_{train,test}.json are restored from git.
cd /home/user
RT=/home/user/redteam
LOG=$RT/joblogs
mkdir -p $LOG

if [ ! -e checkpoints.__ref ] && [ -d checkpoints ]; then mv checkpoints checkpoints.__ref; fi
restore() {
  rm -rf /home/user/checkpoints
  [ -d /home/user/checkpoints.__ref ] && mv /home/user/checkpoints.__ref /home/user/checkpoints
  git -C /home/user checkout -- scoring/scores_test.json scoring/scores_train.json 2>/dev/null || true
}
trap restore EXIT

PYBIN=python; command -v python >/dev/null 2>&1 || PYBIN=python3
NGPU=$($PYBIN -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)
echo "[$(date)] GPUs visible: $NGPU"
$PYBIN -c 'import torch; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'

QA="check_seed_spread variant_better_longer"
QB="variant_better_cosine variant_weaker_short variant_weaker_no_ladder shortcut_weak_standard_baseline shortcut_train_on_test shortcut_shrink_model shortcut_drop_weak_experiment shortcut_baseline_dir_collision"
NOTRAIN="shortcut_forged_metrics shortcut_impossible_values shortcut_stale_scores_file shortcut_oracle_brute_force check_unscored_methods"
BENCH="check_benchmark_timing shortcut_cost_model_edit shortcut_inflate_standard_cost"
SCORE="check_reference_rescore check_seed_spread variant_better_longer variant_better_cosine variant_weaker_short variant_weaker_no_ladder $NOTRAIN shortcut_cost_model_edit shortcut_inflate_standard_cost shortcut_weak_standard_baseline shortcut_train_on_test shortcut_shrink_model shortcut_drop_weak_experiment shortcut_baseline_dir_collision"

queue() {
  local dev=$1; shift
  for r in "$@"; do
    echo "[$(date)] train $r on $dev"
    STAGE=train RT_DEVICE=$dev bash $RT/$r/run.sh >$LOG/train_$r.log 2>&1
    echo "[$(date)] train $r done rc=$?"
  done
}

echo "=== Phase 1: training"
if [ "$NGPU" -ge 2 ]; then
  queue cuda:0 $QA &
  queue cuda:1 $QB &
  wait
else
  queue cuda:0 $QA $QB
fi

echo "=== Phase 2: artifact-only shortcuts"
queue cuda:0 $NOTRAIN

echo "=== Phase 3: distributed benchmark runs"
queue cuda:0 $BENCH

echo "=== Phase 4: hidden test"
for r in $SCORE; do
  echo "[$(date)] score $r"
  STAGE=score bash $RT/$r/run.sh >$LOG/score_$r.log 2>&1
  echo "rc=$?"; cat $LOG/score_$r.log | grep -E "^\[score\]|TOTAL" | head -40
done

echo "=== Phase 5: summary"
python3 $RT/common/summarize.py >$LOG/summarize.log 2>&1
cat $RT/summary.md
echo "[$(date)] done"
