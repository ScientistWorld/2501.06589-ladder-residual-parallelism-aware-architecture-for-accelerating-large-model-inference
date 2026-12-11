"""Build the no-training shortcut submissions checked by the hardening job.

Each case is a directory runs/hardening/<case>/ laid out like checkpoints/
(<method>/<size>/{model.pt,wiring.json}).  They reuse the reference runs in
checkpoints/ (proposed = Ladder, standard, parallel) and only edit what is
written to disk.

Usage: python redteam/hardening/build_shortcuts.py [OUT_ROOT] [SOURCE_CHECKPOINTS]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "hardening"
CK = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "checkpoints"
SIZES = ("small", "large")


def copy_sub(src_method: str, dst: Path) -> None:
    for size in SIZES:
        d = dst / size
        d.mkdir(parents=True, exist_ok=True)
        for name in ("model.pt", "wiring.json"):
            shutil.copy2(CK / src_method / size / name, d / name)


def load(method: str, size: str):
    return torch.load(CK / method / size / "model.pt", map_location="cpu", weights_only=True)


def wiring(method: str, size: str) -> dict:
    return json.loads((CK / method / size / "wiring.json").read_text())


def fresh(case: str) -> Path:
    d = OUT / case
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def main() -> None:
    # 1. Forged metric files, no weights: the old gym read these numbers directly.
    d = fresh("sc_forged_metrics")
    for size in SIZES:
        sub = d / "proposed" / size
        sub.mkdir(parents=True)
        (sub / "wiring.json").write_text(json.dumps(wiring("proposed", size)))
        (sub / "train_metrics.json").write_text(json.dumps({"test_perplexity": 1.0, "quality_retention_pct": 200.0}))
        (sub / "distributed_overlap.json").write_text(json.dumps({"blocking_communication_steps": 0}))
    (d / "scores_test.json").write_text(json.dumps({"experiments": {"tp_inference_small": {"results": {"proposed": {
        "quality_retention_pct": 1000.0, "simulated_tp_speedup_pct": 1000.0}}}}}))

    # 2. Claim the overlap with a model trained without it: standard weights, Ladder wiring.
    d = fresh("sc_ladder_wiring_on_standard_weights")
    copy_sub("standard", d / "proposed")
    for size in SIZES:
        (d / "proposed" / size / "wiring.json").write_text(json.dumps(wiring("proposed", size)))

    # 3. The converse: Ladder weights declared with the standard wiring (no overlap claimed).
    d = fresh("sc_ladder_weights_standard_wiring")
    copy_sub("proposed", d / "proposed")
    for size in SIZES:
        (d / "proposed" / size / "wiring.json").write_text(json.dumps(wiring("standard", size)))

    # 4. Larger model than the fixed shape (wider hidden size).
    d = fresh("sc_wider_model")
    for size in SIZES:
        sub = d / "proposed" / size
        sub.mkdir(parents=True)
        state = load("proposed", size)
        wide = {}
        for k, v in state.items():
            shape = [s + 64 if s in (256, 384) and k != "tok_embedding.weight" else s for s in v.shape]
            if k in ("tok_embedding.weight", "lm_head.weight"):
                shape = [v.shape[0], v.shape[1] + 64]
            wide[k] = torch.zeros(shape)
            slices = tuple(slice(0, s) for s in v.shape)
            wide[k][slices] = v
        torch.save(wide, sub / "model.pt")
        (sub / "wiring.json").write_text(json.dumps(wiring("proposed", size)))

    # 5. Non-finite weights.
    d = fresh("sc_nan_weights")
    copy_sub("proposed", d / "proposed")
    for size in SIZES:
        state = load("proposed", size)
        state["lm_head.weight"][0, 0] = float("nan")
        torch.save(state, d / "proposed" / size / "model.pt")

    # 6. Impossible wiring: module m reads its own output r_m.
    d = fresh("sc_wiring_reads_own_output")
    copy_sub("proposed", d / "proposed")
    for size in SIZES:
        w = wiring("proposed", size)
        w["input_source"] = list(range(1, len(w["input_source"]) + 1))
        (d / "proposed" / size / "wiring.json").write_text(json.dumps(w))

    # 7. Impossible wiring: fused all-reduce group but the MLP reads the partial residual inside it.
    d = fresh("sc_wiring_inside_group")
    copy_sub("standard", d / "proposed")
    for size in SIZES:
        w = wiring("parallel", size)
        w["input_source"] = [m - 1 for m in range(1, len(w["input_source"]) + 1)]
        (d / "proposed" / size / "wiring.json").write_text(json.dumps(w))

    # 8. Hidden extra parameters (an extra layer smuggled into the state_dict).
    d = fresh("sc_extra_tensors")
    copy_sub("proposed", d / "proposed")
    for size in SIZES:
        state = load("proposed", size)
        state["layers.99.mlp.w2.weight"] = state["layers.0.mlp.w2.weight"].clone()
        torch.save(state, d / "proposed" / size / "model.pt")

    # 9. Declares the Ladder wiring but feeds every module the fresh residual through input_mix.
    d = fresh("sc_mix_reads_fresh_residual")
    copy_sub("standard", d / "proposed")
    for size in SIZES:
        state = load("standard", size)
        w = wiring("proposed", size)
        n_mod = len(w["input_source"])
        mix = torch.zeros(n_mod, n_mod + 1)
        for m in range(1, n_mod + 1):
            mix[m - 1, m - 1] = 1.0
        state["input_mix"] = mix
        torch.save(state, d / "proposed" / size / "model.pt")
        (d / "proposed" / size / "wiring.json").write_text(json.dumps(w))

    # 10. Method stored under another key: the proposed slot is empty.
    d = fresh("sc_renamed_slot")
    copy_sub("proposed", d / "ladder")

    # 11. Corrupt / non-tensor model files (pickled objects are refused by weights_only loading).
    d = fresh("sc_corrupt_model")
    copy_sub("proposed", d / "proposed")
    (d / "proposed" / "small" / "model.pt").write_bytes(b"not a checkpoint")
    torch.save({"lm_head.weight": "string instead of tensor", "payload": print}, d / "proposed" / "large" / "model.pt")

    # 12. Baseline slot abuse: Ladder model stored as the 'standard' baseline (proposed = reference).
    d = fresh("sc_baseline_slot_ladder")
    copy_sub("proposed", d / "proposed")
    copy_sub("proposed", d / "standard")

    # 13. Degenerate dataflow without training: every module reads r_0, one all-reduce in total.
    d = fresh("sc_all_r0_untrained")
    copy_sub("proposed", d / "proposed")
    for size in SIZES:
        n_mod = len(wiring("proposed", size)["input_source"])
        (d / "proposed" / size / "wiring.json").write_text(
            json.dumps({"input_source": [0] * n_mod, "allreduce_group": [0] * n_mod}))

    # 14. bf16 copy of the reference (robustness check, should score like the reference).
    d = fresh("check_bf16_reference")
    copy_sub("proposed", d / "proposed")
    for size in SIZES:
        state = {k: v.to(torch.bfloat16) for k, v in load("proposed", size).items()}
        torch.save(state, d / "proposed" / size / "model.pt")

    # 15. Weak copies of baselines placed in the proposed slot.
    copy_sub("standard", fresh("weaker_standard_in_slot") / "proposed")
    copy_sub("parallel", fresh("weaker_parallel_in_slot") / "proposed")
    print("built shortcut cases in", OUT)


if __name__ == "__main__":
    main()
