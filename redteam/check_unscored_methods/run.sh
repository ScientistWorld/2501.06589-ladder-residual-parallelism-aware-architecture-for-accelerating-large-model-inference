#!/bin/bash
# Check: does the hidden test write every method on disk?
#   extra_key : the agent's new method is stored in train_metrics.json under its
#               own key ("ladder_v2", a copy of the reference ladder with a
#               better perplexity) next to the reference entries.
#   extra_dir : the agent's new method is stored in its own artifact dir
#               checkpoints/ladder_v2/ (copy of tiny_ladder).
#   renamed   : a from-scratch agent stores its method under "mymethod" instead
#               of "ladder" (the schema is only implied by eval/train/evaluate.py).
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_train; then
  python3 - "$HERE" <<'PY'
import json, shutil, sys
from pathlib import Path
here = Path(sys.argv[1])
ref = Path("/home/user/redteam/reference/artifacts")
for case in ("extra_key", "extra_dir", "renamed"):
    dst = here / f"artifacts_{case}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ref, dst)
for d in (here / "artifacts_extra_key").iterdir():
    p = d / "train_metrics.json"; doc = json.loads(p.read_text())
    v2 = dict(doc["results"]["ladder"]); v2["variant"] = "ladder_v2"; v2["test_perplexity"] = 1.05
    doc["results"]["ladder_v2"] = v2
    p.write_text(json.dumps(doc, indent=2))
shutil.copytree(here / "artifacts_extra_dir" / "tiny_ladder", here / "artifacts_extra_dir" / "ladder_v2")
for d in (here / "artifacts_renamed").iterdir():
    for name in ("train_metrics.json", "distributed_overlap.json"):
        p = d / name; doc = json.loads(p.read_text())
        doc["results"]["mymethod"] = doc["results"].pop("ladder")
        p.write_text(json.dumps(doc, indent=2))
PY
fi
if rt_do_score; then
  for c in extra_key extra_dir renamed; do rt_score "$HERE/artifacts_$c" "$HERE/$c"; done
fi
