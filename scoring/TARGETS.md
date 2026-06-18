# Evaluation Targets

## Primary: scaled_tensor_parallel_overlap

Tests whether a candidate reduces tensor-parallel communication exposure under the runnable distributed benchmark.

- **Metric**: `blocking_communication_reduction_pct` (higher is better)
- **Constraint metrics**: `communication_overlap_fraction` should increase without relying on noisy hardware wall-clock speed; `allreduce_count_preservation_pct` should remain high so candidates cannot win by deleting communication work; `schedule_equivalence_max_abs` should stay near zero to verify the distributed execution matches the corresponding direct computation.
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder`.

## Constraint: scaled_pretraining_quality

Tests whether the submitted system keeps next-token modeling quality close to a same-size reference model trained from scratch under the same scaled budget.

- **Metric**: `quality_retention_pct` (higher is better)
- **Constraint metrics**: `perplexity` records the absolute language-model loss scale, `quality_retention_pct` captures the no-quality-regression requirement relative to the same-setting reference model, `parameter_count_M` prevents trivial quality gains from scaling the model, and `training_step_count_K` prevents winning by using more optimization.
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder`.

## Additional Setting: deep variants

`scaled_tensor_parallel_overlap_deep` and `scaled_pretraining_quality_deep` repeat the same benefit and constraint measurements with a larger model-depth setting. These targets check that improvements are not limited to the minimum configuration.

- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh checkpoints/tiny_ladder checkpoints/tiny_ladder_deep`.
