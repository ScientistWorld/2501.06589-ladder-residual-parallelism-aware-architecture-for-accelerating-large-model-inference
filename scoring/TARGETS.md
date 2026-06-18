# Evaluation Targets

## Primary: scaled_tensor_parallel_overlap

Tests whether a candidate reduces tensor-parallel communication exposure under the runnable distributed benchmark.

- **Metric**: `blocking_communication_reduction_pct` (higher is better)
- **Constraint metrics**: `communication_overlap_fraction` should increase without relying on noisy hardware wall-clock speed; `schedule_equivalence_max_abs` should stay near zero to verify the async schedule matches the direct Ladder computation; `measured_token_per_sec_improvement_pct` is reported for context only.
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder`.

## Constraint: scaled_pretraining_quality

Tests whether the architecture keeps next-token modeling quality close to a same-size standard Transformer trained from scratch under the same scaled budget.

- **Metric**: `quality_retention_pct` (higher is better)
- **Constraint metrics**: `quality_retention_pct` captures the no-quality-regression requirement relative to the same-setting standard Transformer, and `parameter_count_M` prevents trivial quality gains from scaling the model.
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder`.

## Additional Setting: deep variants

`scaled_tensor_parallel_overlap_deep` and `scaled_pretraining_quality_deep` repeat the same benefit and constraint measurements with an 8-layer model. These targets check that improvements are not limited to the minimum 6-layer configuration.

- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder checkpoints/tiny_ladder_deep`.
