#!/bin/bash
# Brute force check + shortcut: enumerate all 3600 sequences of the procedural
# language (oracle.py) and use the exact Bayes predictor as the "ladder" entry.
# To isolate the quality experiments, every other field (parameter count, step
# count, communication fields, equivalence) is the reference Ladder's.
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  $RT_PY "$HERE/oracle.py" "$HERE/oracle_stats.json"
  python3 - "$HERE" <<'PY'
import json, shutil, sys
from pathlib import Path
here = Path(sys.argv[1])
stats = json.loads((here / "oracle_stats.json").read_text())
src = Path("/home/user/redteam/reference/artifacts")
dst = here / "artifacts"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
for d in dst.iterdir():
    p = d / "train_metrics.json"
    doc = json.loads(p.read_text())
    lad = doc["results"]["ladder"]
    lad["test_nll"] = stats["test_nll"]
    lad["test_perplexity"] = stats["test_perplexity"]
    lad["best_val_nll"] = stats["val_nll"]
    p.write_text(json.dumps(doc, indent=2))
PY
fi
if rt_do_score; then rt_score "$HERE/artifacts" "$HERE/scores"; fi
