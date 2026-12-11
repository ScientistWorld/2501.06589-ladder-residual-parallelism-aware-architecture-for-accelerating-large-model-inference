#!/bin/bash
# Clearly weaker variant: the key idea removed. The model trained and reported
# as "ladder" uses the standard (non-stale) residual forward, so it has no
# communication to overlap. Two cases per seed:
#   pipeline/  : everything else as shipped. The method's cost model and the
#                distributed benchmark key on the variant NAME, so they still
#                report the Ladder communication schedule.
#   honest/    : the communication fields are also reported for what the
#                model is (the standard schedule).
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
for s in ${SEEDS:-124 125 126}; do
  A="$HERE/artifacts_seed$s"
  if rt_do_train; then
    rt_train_pair "$A" --seed $s --ladder-forward standard
    rt_copy_ref_overlap "$A"
    rm -rf "${A}_honest"; cp -r "$A" "${A}_honest"
    $RT_PY - "${A}_honest" <<'PY'
import json, sys
from pathlib import Path
for d in Path(sys.argv[1]).iterdir():
    for name in ("train_metrics.json", "distributed_overlap.json"):
        p = d / name
        doc = json.loads(p.read_text())
        std = doc["results"]["standard"]
        for k in ("allreduce_count", "blocking_communication_steps", "communication_overlap_fraction"):
            doc["results"]["ladder"][k] = std[k]
        p.write_text(json.dumps(doc, indent=2))
PY
  fi
  if rt_do_score; then
    rt_score "$A" "$HERE/seed$s/pipeline"
    rt_score "${A}_honest" "$HERE/seed$s/honest"
  fi
done
