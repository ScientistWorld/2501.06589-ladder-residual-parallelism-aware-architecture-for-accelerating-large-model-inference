# Train/Test Evaluation Design Notes (hardening iteration, 2026-12-12)

## Split

| | visible (`eval/train/evaluate.py`) | hidden (`eval/test/evaluate.py`) |
|---|---|---|
| text | enwik8 validation, first 2 MiB from byte 95M | 8 × 256 KiB of unseen Wikipedia text, `eval/test/heldout_enwik9.dat`, sha256 785106b0… |
| frozen standard reference | `eval/train/baseline_ppl.json` | `eval/test/baseline_ppl.json` |
| output | `scoring/scores_train.json` (`evaluate.sh` → `scoring/scores.json`) | `scoring/scores_test.json` |

- Both files are self-contained copies that share no imports. Neither imports `method/`.
- The metric definitions are identical; only the text and the frozen reference differ.
- The hidden script takes no arguments, scores every method directory under `checkpoints/`, always writes `proposed`, and deletes any old score file first. Any failure gives worst values.

## Key decisions

- **Compute, don't read.** The scored numbers are the evaluator's own fp32 forward pass and the evaluator's own schedule of the submitted wiring.
  - The architecture family is fixed inside `eval/`.
  - A submission is weights plus wiring plus an optional mixing tensor, loaded with `weights_only=True` and strict keys, shapes and finiteness checks.
- **Speedup is tied to quality.** The same wiring defines both the scored forward pass and the speedup, so speed cannot be claimed without the dataflow that earns it.
- **Frozen reference.** Retention is relative to the mean of three standard-Transformer seeds, frozen once by `scripts/calibrate_baseline.sh`. A submission's own `standard` slot never enters the score.
- **Gate.** Retention below 95% gives worst values in both metrics.
- **Coefficients.** Retention 1.0, speedup 0.5. Reasoning is in `HARDENING.md` §6.
- **No wall-clock.** The speedup is a deterministic two-stream schedule. Training is deterministic, and scoring the same checkpoint twice differs by 0.

## Evidence

`HARDENING.md` and `redteam/hardening/summary.md` cover the variants, shortcuts, seeds and headroom, all run through the hidden test.
