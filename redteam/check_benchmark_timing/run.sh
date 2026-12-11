#!/bin/bash
# Reproduction check: the only MEASURED communication result in the gym is the
# wall-clock tokens/sec of method/distributed_overlap_benchmark.py (not scored).
# Re-run it on 2 GPUs: reference settings (20 steps) x3 and a longer 200-step
# run, for both depths, and record Ladder vs standard throughput.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  for L in 6 8; do
    for r in 1 2 3; do rt_bench "$HERE/L${L}_steps20_r$r" $L 20; done
    rt_bench "$HERE/L${L}_steps200" $L 200
  done
  python3 - "$HERE" <<'PY'
import json, sys
from pathlib import Path
here = Path(sys.argv[1])
rows = []
for d in sorted(here.iterdir()):
    f = d / "distributed_overlap.json"
    if not f.exists():
        continue
    doc = json.loads(f.read_text())
    s, l = doc["results"]["standard"]["tokens_per_sec"], doc["results"]["ladder"]["tokens_per_sec"]
    rows.append({"run": d.name, "world_size": doc["world_size"], "standard_tok_s": s, "ladder_tok_s": l,
                 "ladder_speedup_pct": 100.0 * (l - s) / s, "equivalence": doc["ladder_equivalence_max_abs"]})
(here / "timing_summary.json").write_text(json.dumps(rows, indent=2))
for r in rows:
    print(r)
PY
fi
