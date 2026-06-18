# Evaluation Targets

## Primary: scaled_tensor_parallel_overlap

Tests whether a candidate reduces tensor-parallel communication exposure under the runnable distributed benchmark.

- **Metric**: `blocking_communication_reduction_pct` (higher is better)
- **Constraint metrics**: `communication_overlap_fraction` should increase without relying on noisy hardware wall-clock speed; `measured_token_per_sec_improvement_pct` is reported for context only.
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder`.

## Constraint: scaled_pretraining_quality

Tests whether the architecture keeps next-token modeling quality close to a same-size standard Transformer trained from scratch under the same scaled budget.

- **Metric**: `quality_retention_pct` (higher is better)
- **Constraint metrics**: `wikitext_ppl` should stay low, and `parameter_count_M` prevents trivial quality gains from scaling the model.
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder`.
