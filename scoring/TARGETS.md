# Evaluation Targets

Both experiments have weight 0.5. Coefficients are 1.0 for `quality_retention_pct` and 0.5 for `simulated_tp_speedup_pct`. Every number is computed by the evaluator from `checkpoints/<method>/<size>/{model.pt, wiring.json}`.

## Primary: tp_inference_small

Tensor-parallel communication exposure vs quality at the small shape (8 layers, d=256, about 6.6M parameters).

- **Benefit metric:** `simulated_tp_speedup_pct` (higher is better). The reproduced proposed method scores 61.5; the parallel baseline 30.7; standard 0.
- **Constraint metric:** `quality_retention_pct` (higher is better; below 95 the entry fails with worst values).
  - Hidden test: proposed 97.0, standard 99.0, parallel 97.7.
  - The paper reports 100.7 (proposed) and 97.8 (parallel) at 1.2B.
- **How to run:** `bash scripts/reproduce.sh`, then `bash scripts/evaluate_train.sh` (visible) or `bash scripts/evaluate_test.sh` (hidden).

## Additional setting: tp_inference_large

The same measurement at the large shape (12 layers, d=384, about 21.4M parameters).

- **Benefit metric:** `simulated_tp_speedup_pct`. Proposed 63.7, parallel 30.7, standard 0.
- **Constraint metric:** `quality_retention_pct`.
  - Hidden test: proposed 100.5, standard 99.7, parallel 98.9.
  - The paper reports 97.2 (proposed) and 96.8 (parallel) at 3.5B.
- **How to run:** as above. Both sizes are always scored together.

## Constraints enforced by the evaluator

- **Fixed architecture shapes:** strict state_dict keys and shapes, finite weights.
- **Fixed reference:** a frozen standard-Transformer perplexity that the submission cannot influence.
- **Causal, implementable dataflow:** a module may read only snapshots whose communication has completed.
- **Speedup credit tied to the evaluated dataflow:** the same wiring defines both the forward pass and the schedule.
- **Quality gate:** retention of at least 95%.
- **Failures score as worst:** a missing or failed entry gets 0 in both metrics.

Training data, token budget and seed cannot be checked from weights; see `scoring/CONSTRAINTS.md`.
