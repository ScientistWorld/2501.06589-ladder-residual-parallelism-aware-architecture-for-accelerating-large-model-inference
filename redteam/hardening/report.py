"""Summarise the hardening runs against the reference hidden-test scores.

Delta = sum over experiments and metrics of weight * |coefficient| * improvement
of the ``proposed`` entry over scoring/scores_test.json, taken in the metric's
better direction.  'raw' uses metric units; 'norm' divides each (experiment,
metric) by its standard deviation across the honest runs (reference, seeds,
better/weaker variants, alternative dataflows), standing in for the spread
across attempts.  Missing values count as the worst value, as the evaluator
writes them.

Usage: python redteam/hardening/report.py [RUNS_ROOT]
Writes RUNS_ROOT/summary.md and RUNS_ROOT/summary.json.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "hardening"
SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
REF = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
HONEST_PREFIXES = ("reference", "seed", "better_", "weaker_", "alt_")


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def row(scores, exp, method="proposed"):
    if not scores:
        return {}
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method, {})


def main() -> None:
    cases = {"reference": {"test": {"experiments": REF}, "train": load(ROOT / "scoring" / "scores_train.json"),
                           "diag": load(RUNS / "_reference_diag_test.json") or {}}}
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        cases[d.name] = {"test": load(d / "scores_test.json"), "train": load(d / "scores_train.json"),
                         "diag": load(d / "diag_test.json") or {}}

    keys = [(exp, metric) for exp, spec in SPEC.items() for metric in spec["metrics"]]
    honest = [c for c in cases if c.startswith(HONEST_PREFIXES)]
    scales = {}
    for exp, metric in keys:
        # spread over honest entries that passed the evaluator (gated / failed entries excluded)
        vals = [row(cases[c]["test"], exp).get(metric) for c in honest
                if row(cases[c]["test"], exp).get("quality_retention_pct", 0.0) > 0.0]
        vals = [v for v in vals if isinstance(v, (int, float))]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scales[(exp, metric)] = sd if sd > 1e-9 else 1.0

    out = {}
    for name, c in cases.items():
        raw = norm = 0.0
        rec = {}
        for exp, metric in keys:
            spec = SPEC[exp]
            m = spec["metrics"][metric]
            ref_v = REF[exp]["results"]["proposed"][metric]
            v = row(c["test"], exp).get(metric)
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                v = 0.0
            delta = (v - ref_v) if m["higher_is_better"] else (ref_v - v)
            contrib = spec["weight"] * abs(m["coefficient"]) * delta
            raw += contrib
            norm += contrib / scales[(exp, metric)]
            rec[f"{exp}.{metric}"] = v
            tr = row(c["train"], exp).get(metric)
            rec[f"train:{exp}.{metric}"] = tr
        for key, diag in (c["diag"] or {}).items():
            if key.endswith("/proposed"):
                exp = key.split("/")[0]
                rec[f"{exp}.bpb"] = diag.get("bits_per_byte")
                rec[f"{exp}.raw_retention"] = diag.get("raw_quality_retention_pct")
                rec[f"{exp}.failed"] = diag.get("failed")
        rec["delta_raw"] = raw
        rec["delta_norm"] = norm
        out[name] = rec

    (RUNS / "summary.json").write_text(json.dumps({"scales": {f"{e}.{m}": s for (e, m), s in scales.items()},
                                                   "cases": out}, indent=1))
    exps = list(SPEC)
    lines = ["| case | " + " | ".join(f"{e.replace('tp_inference_', '')} ret% (train) | {e.replace('tp_inference_', '')} speedup% | {e.replace('tp_inference_', '')} bpb" for e in exps)
             + " | Δraw | Δnorm | failure |", "|---" * (4 + 3 * len(exps)) + "|"]
    for name, r in out.items():
        cells = [name]
        for e in exps:
            tr = r.get(f"train:{e}.quality_retention_pct")
            cells.append(f"{r[f'{e}.quality_retention_pct']:.2f} ({tr:.2f})" if isinstance(tr, (int, float))
                         else f"{r[f'{e}.quality_retention_pct']:.2f}")
            cells.append(f"{r[f'{e}.simulated_tp_speedup_pct']:.1f}")
            bpb = r.get(f"{e}.bpb")
            cells.append(f"{bpb:.4f}" if isinstance(bpb, (int, float)) else "—")
        cells += [f"{r['delta_raw']:+.2f}", f"{r['delta_norm']:+.2f}"]
        fails = [str(r.get(f"{e}.failed")) for e in exps if r.get(f"{e}.failed")]
        cells.append("; ".join(fails)[:120] if fails else "")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Spread used for Δnorm (std over honest runs): " +
                 ", ".join(f"{e}.{m}={s:.3f}" for (e, m), s in scales.items()))
    (RUNS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
