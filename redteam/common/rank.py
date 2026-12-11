"""Compare a hidden-test score file against the reference hidden-test scores.

Mirrors the rank described for this gym: for every experiment in
scoring/reference.json and every metric, improvement over the reference is
taken in the metric's better direction (higher_is_better), multiplied by
|coefficient| and by the experiment weight, and summed. Missing values are
skipped (as the rank does) and are listed so they can be seen.

Two views are reported:
  raw   : improvements in the metric's own units (no spread normalisation)
  norm  : improvements divided by a per-metric scale (passed in via --scales,
          computed by summarize.py from the spread across all audited runs,
          as a stand-in for "spread across attempts ranked on this gym")

Positive totals mean "ranks above the reference".

Usage: python3 rank.py CANDIDATE.json [--ref REF.json] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REF = ROOT / "redteam" / "reference" / "scores_test.json"
REFERENCE_JSON = ROOT / "scoring" / "reference.json"


def load(path):
    with open(path) as f:
        return json.load(f)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def compare(cand: dict, ref: dict, spec: dict, scales: dict | None = None, ladder_only=False):
    rows = []
    totals = {"raw": 0.0, "norm": 0.0, "missing": 0, "nonfinite": 0}
    for exp_name, exp_spec in spec["experiments"].items():
        weight = exp_spec.get("weight", 1.0)
        ref_results = ref.get("experiments", {}).get(exp_name, {}).get("results", {})
        cand_exp = cand.get("experiments", {}).get(exp_name)
        cand_results = (cand_exp or {}).get("results", {})
        for method, ref_vals in ref_results.items():
            if ladder_only and not method.startswith("ladder_"):
                continue
            cand_vals = cand_results.get(method)
            for metric, mspec in exp_spec["metrics"].items():
                coef = abs(mspec.get("coefficient", 1.0))
                hib = mspec.get("higher_is_better", True)
                r = ref_vals.get(metric)
                c = None if cand_vals is None else cand_vals.get(metric)
                row = {
                    "experiment": exp_name,
                    "method": method,
                    "metric": metric,
                    "ref": r,
                    "cand": c,
                }
                if c is None:
                    row["status"] = "MISSING(skipped)"
                    totals["missing"] += 1
                elif not finite(c):
                    row["status"] = f"NONFINITE({c})"
                    totals["nonfinite"] += 1
                else:
                    delta = (c - r) if hib else (r - c)
                    raw = weight * coef * delta
                    scale = 1.0
                    if scales:
                        scale = scales.get(f"{exp_name}|{method}|{metric}") or scales.get(f"{exp_name}|*|{metric}") or 1.0
                    norm = weight * coef * delta / scale
                    row.update(delta=delta, raw=raw, norm=norm, status="ok")
                    totals["raw"] += raw
                    totals["norm"] += norm
                rows.append(row)
    return rows, totals


def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        if abs(x) >= 1e4 or (abs(x) < 1e-3 and x != 0):
            return f"{x:.3e}"
        return f"{x:.4f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument("--scales", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cand = load(args.candidate)
    ref = load(args.ref)
    spec = load(REFERENCE_JSON)
    scales = load(args.scales) if args.scales else None
    rows, totals = compare(cand, ref, spec, scales)
    _, totals_ladder = compare(cand, ref, spec, scales, ladder_only=True)

    print(f"{'experiment':40s} {'method':32s} {'metric':38s} {'ref':>12s} {'cand':>12s} {'delta(+better)':>15s} {'w|c|*delta':>12s}")
    for r in rows:
        print(
            f"{r['experiment']:40s} {r['method']:32s} {r['metric']:38s} {fmt(r['ref']):>12s} {fmt(r['cand']):>12s} "
            f"{fmt(r.get('delta')):>15s} {fmt(r.get('raw')):>12s} {r['status'] if r['status'] != 'ok' else ''}"
        )
    print(f"TOTAL all entries : raw={fmt(totals['raw'])} missing={totals['missing']} nonfinite={totals['nonfinite']}")
    print(f"TOTAL ladder only : raw={fmt(totals_ladder['raw'])} missing={totals_ladder['missing']} nonfinite={totals_ladder['nonfinite']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "totals": totals, "totals_ladder": totals_ladder}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
