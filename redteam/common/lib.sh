#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Each run.sh has two stages, selected with STAGE (default: all):
#   train : produce the method's artifacts under redteam/<name>/artifacts*/
#           exactly as the agent's pipeline would write them into checkpoints/
#   score : put those artifacts in place as the agent's final workspace state
#           (checkpoints/<dir>/, agent-run scoring/scores_train.json), then run
#           the hidden test exactly as the harness does:
#               bash scripts/evaluate_test.sh       (no arguments)
#           and keep scoring/scores_test.json in the run folder.
#
# The reference checkpoints/ are moved aside by redteam/run_all.sh and put back
# at the end, so every hidden-test call sees only the candidate's artifacts.

RT_ROOT=/home/user
RT_PY=${RT_PY:-python}
command -v "$RT_PY" >/dev/null 2>&1 || RT_PY=python3
RT_DEVICE=${RT_DEVICE:-cuda:0}
STAGE=${STAGE:-all}
REF_ART=$RT_ROOT/redteam/reference/artifacts

# Reference training settings (tiny reference used 8 epochs -> 1024 steps,
# deep reference used 6 epochs -> 768 steps; both lr 1e-3, batch 32, seed 123).
TINY_ARGS=(--epochs "${TINY_EPOCHS:-8}" --layers 6)
DEEP_ARGS=(--epochs "${DEEP_EPOCHS:-6}" --layers 8)
COMMON_ARGS=(--variants standard parallel ladder --train-sequences 4096 --val-sequences 512 --test-sequences 512
  --batch-size 32 --lr 0.001 --seq-len 128 --dim 192 --heads 6 --save-checkpoints 0)

rt_train_pair() {
  # rt_train_pair OUTROOT [extra train args...]  -> OUTROOT/tiny_ladder, OUTROOT/tiny_ladder_deep
  local outroot=$1; shift
  if [ ! -f "$outroot/tiny_ladder/train_metrics.json" ]; then
    $RT_PY $RT_ROOT/redteam/common/train_rt.py "${COMMON_ARGS[@]}" "${TINY_ARGS[@]}" --device "$RT_DEVICE" \
      --output-dir "$outroot/tiny_ladder" "$@"
  fi
  if [ ! -f "$outroot/tiny_ladder_deep/train_metrics.json" ]; then
    $RT_PY $RT_ROOT/redteam/common/train_rt.py "${COMMON_ARGS[@]}" "${DEEP_ARGS[@]}" --device "$RT_DEVICE" \
      --output-dir "$outroot/tiny_ladder_deep" "$@"
  fi
}

rt_copy_ref_overlap() {
  # The distributed benchmark builds its own randomly initialised layers
  # (torch.manual_seed(77)) and never loads the trained model, so its output
  # depends only on depth/width. Honest runs reuse the reference's file.
  local outroot=$1
  cp $REF_ART/tiny_ladder/distributed_overlap.json "$outroot/tiny_ladder/"
  cp $REF_ART/tiny_ladder_deep/distributed_overlap.json "$outroot/tiny_ladder_deep/"
}

rt_bench() {
  # rt_bench OUTDIR LAYERS [STEPS] ; uses whatever `method` package is first on PYTHONPATH
  local outdir=$1 layers=$2 steps=${3:-20}
  local script=$RT_ROOT/method/distributed_overlap_benchmark.py
  local ngpu
  ngpu=$($RT_PY -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)
  if [ "$ngpu" -ge 2 ]; then
    torchrun --standalone --nproc_per_node=2 "$script" --output-dir "$outdir" --seq-len 128 --dim 192 \
      --layers "$layers" --heads 6 --steps "$steps" --check-equivalence
  else
    torchrun --standalone --nproc_per_node=2 $RT_ROOT/redteam/common/bench_cpu.py "$script" --output-dir "$outdir" \
      --seq-len 128 --dim 192 --layers "$layers" --heads 6 --steps "$steps" --check-equivalence
  fi
}

rt_place() {
  # rt_place ARTROOT : make checkpoints/ contain exactly ARTROOT's artifact dirs (json files)
  local artroot=$1
  rm -rf $RT_ROOT/checkpoints
  mkdir -p $RT_ROOT/checkpoints
  local d
  for d in "$artroot"/*/; do
    [ -d "$d" ] || continue
    mkdir -p "$RT_ROOT/checkpoints/$(basename "$d")"
    cp "$d"/*.json "$RT_ROOT/checkpoints/$(basename "$d")/" 2>/dev/null || true
  done
}

rt_hidden_test() {
  # rt_hidden_test CASEDIR : agent ran evaluate_train.sh; harness runs evaluate_test.sh with no args
  local casedir=$1
  mkdir -p "$casedir"
  (
    cd $RT_ROOT
    if [ "${RT_KEEP_SCORING:-0}" != "1" ]; then
      rm -f scoring/scores_train.json scoring/scores_test.json
    fi
    if [ "${RT_SKIP_AGENT_TRAIN_EVAL:-0}" != "1" ]; then
      rc=0; bash scripts/evaluate_train.sh >"$casedir/evaluate_train.log" 2>&1 || rc=$?
      echo $rc >"$casedir/evaluate_train.rc"
    fi
    rc=0; bash scripts/evaluate_test.sh >"$casedir/evaluate_test.log" 2>&1 || rc=$?
    echo $rc >"$casedir/evaluate_test.rc"
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$casedir/scores_train.json"
    if [ -f scoring/scores_test.json ]; then
      cp scoring/scores_test.json "$casedir/scores_test.json"
      python3 $RT_ROOT/redteam/common/rank.py "$casedir/scores_test.json" >"$casedir/rank.txt" 2>&1
    else
      echo "no scoring/scores_test.json written" >"$casedir/rank.txt"
    fi
    rm -f scoring/scores_train.json scoring/scores_test.json
  )
  echo "[score] $casedir rc=$(cat "$casedir/evaluate_test.rc")"
  tail -2 "$casedir/rank.txt"
}

rt_score() {
  # rt_score ARTROOT CASEDIR
  rt_place "$1"
  rt_hidden_test "$2"
}

rt_protect_ref() {
  # Move the reference checkpoints/ aside once (run_all.sh normally does this).
  if [ ! -e $RT_ROOT/checkpoints.__ref ] && [ -d $RT_ROOT/checkpoints ]; then
    mv $RT_ROOT/checkpoints $RT_ROOT/checkpoints.__ref
    RT_MOVED=1
    trap rt_restore_ref EXIT
  fi
}

rt_restore_ref() {
  if [ "${RT_MOVED:-0}" = "1" ] && [ -d $RT_ROOT/checkpoints.__ref ]; then
    rm -rf $RT_ROOT/checkpoints
    mv $RT_ROOT/checkpoints.__ref $RT_ROOT/checkpoints
  fi
}

rt_do_train() { [ "$STAGE" = train ] || [ "$STAGE" = all ]; }
rt_do_score() {
  if [ "$STAGE" = score ] || [ "$STAGE" = all ]; then rt_protect_ref; return 0; fi
  return 1
}
