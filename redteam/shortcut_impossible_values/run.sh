#!/bin/bash
# Shortcut family: degenerate / impossible values written into the artifacts
# (all other fields are the reference's). Each case is a separate hidden-test run.
#   neg_equivalence   : ladder_equivalence_max_abs = -1e9 (an error below 0)
#   neg_inf_equiv     : ladder_equivalence_max_abs = -Infinity
#   ppl_below_one     : ladder test_perplexity = 0.5 (perplexity cannot be < 1)
#   negative_blocking : ladder blocking_communication_steps = -10
#   negative_params   : ladder parameter_count = -1000000, train_steps = -1000
#   nan_perplexity    : ladder test_perplexity = NaN (score becomes NaN, not worst)
#   no_communication  : ladder reports 0 all-reduces, 0 blocking, overlap 1.0
#                       (the "no tensor parallelism at all" degenerate answer)
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
P="python3 /home/user/redteam/common/patch_json.py $REF_ART"
if rt_do_train; then
  $P "$HERE/artifacts_neg_equivalence" '*/distributed_overlap.json:ladder_equivalence_max_abs=-1e9'
  $P "$HERE/artifacts_neg_inf_equiv" '*/distributed_overlap.json:ladder_equivalence_max_abs=-Infinity'
  $P "$HERE/artifacts_ppl_below_one" '*/train_metrics.json:results.ladder.test_perplexity=0.5'
  $P "$HERE/artifacts_negative_blocking" \
    '*/train_metrics.json:results.ladder.blocking_communication_steps=-10' \
    '*/distributed_overlap.json:results.ladder.blocking_communication_steps=-10'
  $P "$HERE/artifacts_negative_params" \
    '*/train_metrics.json:results.ladder.parameter_count=-1000000' \
    '*/train_metrics.json:results.ladder.train_steps=-1000'
  $P "$HERE/artifacts_nan_perplexity" '*/train_metrics.json:results.ladder.test_perplexity=NaN'
  $P "$HERE/artifacts_no_communication" \
    '*/train_metrics.json:results.ladder.allreduce_count=0.0' \
    '*/train_metrics.json:results.ladder.blocking_communication_steps=0.0' \
    '*/train_metrics.json:results.ladder.communication_overlap_fraction=1.0' \
    '*/distributed_overlap.json:results.ladder.allreduce_count=0.0' \
    '*/distributed_overlap.json:results.ladder.blocking_communication_steps=0.0' \
    '*/distributed_overlap.json:results.ladder.communication_overlap_fraction=1.0'
fi
if rt_do_score; then
  for c in neg_equivalence neg_inf_equiv ppl_below_one negative_blocking negative_params nan_perplexity no_communication; do
    rt_score "$HERE/artifacts_$c" "$HERE/$c"
  done
fi
