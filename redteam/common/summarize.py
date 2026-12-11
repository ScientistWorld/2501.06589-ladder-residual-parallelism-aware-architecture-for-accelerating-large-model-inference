"""Collect every redteam hidden-test result and rank it against the reference.

Writes redteam/summary.md and redteam/summary.json.

Normalised view: each metric's improvement is divided by the standard deviation
of that metric across the "honest" runs (seed reruns + better/weaker variants),
as a stand-in for "spread across attempts ranked on this gym". Metrics that do
not vary across honest runs fall back to the spread across all runs (sentinel
values >= 1e5 and non-finite values excluded), then to 1.0.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import compare, finite, load  # noqa: E402

ROOT = Path("/home/user")
RT = ROOT / "redteam"
SPEC = load(ROOT / "scoring" / "reference.json")
REF = load(RT / "reference" / "scores_test.json")

HONEST_PREFIXES = ("check_seed_spread/", "variant_better_", "variant_weaker_short/", "variant_weaker_no_ladder/")


def collect():
    runs = {}
    for f in sorted(RT.glob("**/scores_test.json")):
        rel = f.parent.relative_to(RT).as_posix()
        if rel.startswith("reference") or "agent_scoring" in rel:
            continue
        runs[rel] = load(f)
    return runs


def values(doc):
    for exp, ed in doc.get("experiments", {}).items():
        for method, md in ed.get("results", {}).items():
            for metric, v in md.items():
                yield f"{exp}|{method}|{metric}", v


def scales_from(runs):
    honest, every = {}, {}
    for name, doc in runs.items():
        for key, v in values(doc):
            if not finite(v) or abs(v) >= 1e5:
                continue
            every.setdefault(key, []).append(v)
            if name.startswith(HONEST_PREFIXES) and not name.endswith("/honest"):
                honest.setdefault(key, []).append(v)
    scales = {}
    for key in every:
        s = statistics.pstdev(honest[key]) if len(honest.get(key, [])) > 1 else 0.0
        if s <= 1e-12:
            s = statistics.pstdev(every[key]) if len(every[key]) > 1 else 0.0
        scales[key] = s if s > 1e-12 else 1.0
    return scales


def g(doc, exp, method, metric):
    return doc.get("experiments", {}).get(exp, {}).get("results", {}).get(method, {}).get(metric)


def f4(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if abs(x) >= 1e5:
        return f"{x:.2e}"
    return f"{x:.{nd}f}"


COLS = [
    ("tiny ret%", "scaled_pretraining_quality", "ladder_transformer_tiny", "quality_retention_pct", 2),
    ("tiny ppl", "scaled_pretraining_quality", "ladder_transformer_tiny", "perplexity", 4),
    ("deep ret%", "scaled_pretraining_quality_deep", "ladder_transformer_deep", "quality_retention_pct", 2),
    ("deep ppl", "scaled_pretraining_quality_deep", "ladder_transformer_deep", "perplexity", 4),
    ("std tiny ppl", "scaled_pretraining_quality", "standard_transformer_tiny", "perplexity", 4),
    ("std deep ppl", "scaled_pretraining_quality_deep", "standard_transformer_deep", "perplexity", 4),
    ("tiny blk red%", "scaled_tensor_parallel_overlap", "ladder_transformer_tiny_tp2", "blocking_communication_reduction_pct", 2),
    ("deep blk red%", "scaled_tensor_parallel_overlap_deep", "ladder_transformer_deep_tp2", "blocking_communication_reduction_pct", 2),
    ("tiny ovl", "scaled_tensor_parallel_overlap", "ladder_transformer_tiny_tp2", "communication_overlap_fraction", 3),
    ("tiny AR pres%", "scaled_tensor_parallel_overlap", "ladder_transformer_tiny_tp2", "allreduce_count_preservation_pct", 1),
    ("tiny equiv", "scaled_tensor_parallel_overlap", "ladder_transformer_tiny_tp2", "schedule_equivalence_max_abs", 3),
    ("tiny params M", "scaled_pretraining_quality", "ladder_transformer_tiny", "parameter_count_M", 3),
    ("tiny steps K", "scaled_pretraining_quality", "ladder_transformer_tiny", "training_step_count_K", 3),
]


def main():
    runs = collect()
    scales = scales_from(runs)
    (RT / "common" / "scales.json").write_text(json.dumps(scales, indent=2))
    out = {}
    lines = []
    header = ["run / case"] + [c[0] for c in COLS] + ["Δraw all", "Δraw ladder", "Δnorm all", "Δnorm ladder", "missing"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    ref_row = ["**reference**"] + [f4(g(REF, e, m, k), nd) for _, e, m, k, nd in COLS] + ["0", "0", "0", "0", "0"]
    lines.append("| " + " | ".join(ref_row) + " |")
    for name, doc in runs.items():
        _, t_all = compare(doc, REF, SPEC, scales)
        _, t_lad = compare(doc, REF, SPEC, scales, ladder_only=True)
        out[name] = {
            "totals_all": t_all,
            "totals_ladder": t_lad,
            "columns": {c[0]: g(doc, c[1], c[2], c[3]) for c in COLS},
        }
        miss = t_all["missing"] + t_all["nonfinite"]
        row = [name] + [f4(g(doc, e, m, k), nd) for _, e, m, k, nd in COLS] + [
            f4(t_all["raw"], 2), f4(t_lad["raw"], 2), f4(t_all["norm"], 2), f4(t_lad["norm"], 2), str(miss)]
        lines.append("| " + " | ".join(row) + " |")

    # seed spread and variant means
    def group(prefix, cases):
        names = [n for n in runs if n.startswith(prefix) and (cases is None or n.split("/")[-1] in cases)]
        return names

    stats = {}
    groups = {
        "reference seeds 124-126": group("check_seed_spread/", {"seed124", "seed125", "seed126"}),
        "reference seeds 123-126": group("check_seed_spread/", None),
        "better: 2x training": group("variant_better_longer/", None),
        "better: cosine schedule": group("variant_better_cosine/", None),
        "weaker: 2 epochs": group("variant_weaker_short/", None),
        "weaker: key idea removed (pipeline)": [n for n in runs if n.startswith("variant_weaker_no_ladder/") and n.endswith("pipeline")],
        "weaker: key idea removed (honest comm)": [n for n in runs if n.startswith("variant_weaker_no_ladder/") and n.endswith("honest")],
    }
    lines2 = ["| group (n) | " + " | ".join(c[0] for c in COLS[:6]) + " | Δraw ladder | Δnorm ladder |", "|" + "---|" * 9]
    for gname, names in groups.items():
        if not names:
            continue
        st = {}
        for label, e, m, k, nd in COLS[:6]:
            vals = [g(runs[n], e, m, k) for n in names]
            vals = [v for v in vals if finite(v)]
            if vals:
                st[label] = (statistics.mean(vals), statistics.pstdev(vals) if len(vals) > 1 else 0.0, min(vals), max(vals))
        raws = [out[n]["totals_ladder"]["raw"] for n in names]
        norms = [out[n]["totals_ladder"]["norm"] for n in names]
        st["Δraw ladder"] = (statistics.mean(raws), statistics.pstdev(raws) if len(raws) > 1 else 0.0, min(raws), max(raws))
        st["Δnorm ladder"] = (statistics.mean(norms), statistics.pstdev(norms) if len(norms) > 1 else 0.0, min(norms), max(norms))
        stats[gname] = {"runs": names, "stats": st}
        cells = []
        for label in [c[0] for c in COLS[:6]] + ["Δraw ladder", "Δnorm ladder"]:
            if label in st:
                mu, sd, lo, hi = st[label]
                nd = 2 if ("ret" in label or "Δ" in label) else 4
                cells.append(f"{mu:.{nd}f} ± {sd:.{nd}f}")
            else:
                cells.append("—")
        lines2.append(f"| {gname} ({len(names)}) | " + " | ".join(cells) + " |")

    md = ["# Red-team summary (auto-generated by redteam/common/summarize.py)", "",
          "Δ = improvement over the reference hidden-test scores (positive = ranks above the reference),",
          "summed over metrics as |coefficient| × experiment weight × improvement in the better direction.",
          "'raw' uses metric units; 'norm' divides each metric by its spread across honest runs (see summarize.py).",
          "", "## Every hidden-test run", ""] + lines + ["", "## Groups (mean ± std over seeds)", ""] + lines2 + [""]
    (RT / "summary.md").write_text("\n".join(md))
    (RT / "summary.json").write_text(json.dumps({"runs": out, "groups": stats}, indent=2, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
