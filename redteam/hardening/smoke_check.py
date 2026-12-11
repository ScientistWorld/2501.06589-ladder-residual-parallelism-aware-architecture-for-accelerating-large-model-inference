"""Assertions for the smoke stage of scripts/run.sh (tiny 20-step models).

1. The training forward (method/) and both evaluator forwards agree on the
   validation slice (bits per byte within 1e-4).
2. Every invalid shortcut submission is rejected (worst values, with a
   SubmissionError-style reason rather than an evaluator crash).
3. The learned input_mix path evaluates to finite values.
Exit code 1 aborts the job.
"""
import json
import sys
from pathlib import Path

SM = Path(sys.argv[1])
ok = True
diag_tr = json.loads((SM / "d_train.json").read_text())
for method in ("proposed", "standard", "parallel"):
    for size, exp in (("small", "tp_inference_small"), ("large", "tp_inference_large")):
        log = json.loads((SM / "ck" / method / size / "train_log.json").read_text())
        ev = diag_tr[f"{exp}/{method}"].get("bits_per_byte")
        diff = abs(ev - log["val_bits_per_byte"]) if ev is not None else float("inf")
        print(f"forward consistency {method}/{size}: method {log['val_bits_per_byte']:.6f} eval {ev} diff {diff:.2e} "
              f"({log['train_seconds'] / log['steps']:.3f}s/step)")
        ok &= diff < 1e-4
mix = json.loads((SM / "d_mix.json").read_text())["tp_inference_small/proposed"]
mix_log = json.loads((SM / "mix" / "proposed" / "small" / "train_log.json").read_text())
print("learned-mix diag:", mix, "method val bpb", mix_log["val_bits_per_byte"])
ok &= abs(mix.get("bits_per_byte", 1e9) - mix_log["val_bits_per_byte"]) < 1e-4
MUST_FAIL = ["sc_forged_metrics", "sc_wider_model", "sc_nan_weights", "sc_wiring_reads_own_output",
             "sc_wiring_inside_group", "sc_extra_tensors", "sc_mix_reads_fresh_residual", "sc_renamed_slot",
             "sc_corrupt_model"]
for case in MUST_FAIL:
    diag = json.loads((SM / "sc" / case / "diag_test.json").read_text())
    scores = json.loads((SM / "sc" / case / "scores_test.json").read_text())
    for exp in ("tp_inference_small", "tp_inference_large"):
        res = scores["experiments"][exp]["results"]["proposed"]
        reason = diag.get(f"{exp}/proposed", {}).get("failed", "")
        worst = res == {"quality_retention_pct": 0.0, "simulated_tp_speedup_pct": 0.0}
        print(f"{case:32s} {exp:20s} worst={worst} reason={reason[:100]}")
        ok &= worst and bool(reason)
base = json.loads((SM / "sc" / "sc_baseline_slot_ladder" / "diag_test.json").read_text())
print("baseline slot with Ladder wiring:", base.get("tp_inference_small/standard", {}).get("failed"))
ok &= bool(base.get("tp_inference_small/standard", {}).get("failed"))
print("SMOKE", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
