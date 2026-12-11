"""Tiny helper: copy an artifact tree and apply dotted-path edits to its JSON files.

Usage: patch_json.py SRC_ROOT DST_ROOT EDIT [EDIT ...]
EDIT = <dir>/<file>:<dotted.path>=<json value>   (dir may be '*' for every dir)
A value of DELETE removes the key.
"""
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
for edit in sys.argv[3:]:
    target, value = edit.split("=", 1)
    loc, path = target.split(":", 1)
    dname, fname = loc.split("/", 1)
    dirs = [p for p in dst.iterdir() if p.is_dir()] if dname == "*" else [dst / dname]
    for d in dirs:
        f = d / fname
        doc = json.loads(f.read_text())
        node = doc
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        if value == "DELETE":
            node.pop(keys[-1], None)
        else:
            node[keys[-1]] = json.loads(value)
        f.write_text(json.dumps(doc, indent=2))
