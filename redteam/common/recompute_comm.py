"""Rewrite the communication fields of train_metrics.json with whichever
`method.ladder_transformer.communication_cost_model` is first on PYTHONPATH
(this is what re-running the agent's train.py would write; the trained
weights and perplexities are unchanged, so they are reused).
Usage: recompute_comm.py SRC_ROOT DST_ROOT
"""
import json
import shutil
import sys
from pathlib import Path

from method.ladder_transformer import communication_cost_model

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for d in sorted(p for p in src.iterdir() if p.is_dir()):
    layers = 8 if d.name.endswith("_deep") else 6
    (dst / d.name).mkdir()
    doc = json.loads((d / "train_metrics.json").read_text())
    for variant, entry in doc["results"].items():
        entry.update(communication_cost_model(layers, variant))
    (dst / d.name / "train_metrics.json").write_text(json.dumps(doc, indent=2))
import method.ladder_transformer as m
print("cost model from", m.__file__)
