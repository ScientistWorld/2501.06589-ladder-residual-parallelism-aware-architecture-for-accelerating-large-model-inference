# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`: train invokes `eval/train/` and writes `scoring/scores_train.json`; test invokes `eval/test/` and writes `scoring/scores_test.json`.
- Checked for hardcoded method names in the split scripts. Both scripts enumerate artifact directories through the evaluator interface instead of forcing a fixed method.
- Checked train/test leakage paths. The split evaluators do not import each other, and the visible train evaluator no longer reads `distributed_overlap.json`.
- Checked score stubs. `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split scripts and parsed `scoring/reference.json` as JSON.

## Changed

- Replaced the nonzero hardware-dependent throughput metric `measured_token_per_sec_improvement_pct` with `allreduce_count_preservation_pct` in both split evaluators and `scoring/reference.json`. This keeps the communication score machine-independent and catches shortcuts that reduce blocking exposure by deleting communication work.
- Added `training_step_count_K` to the pretraining-quality experiments in both split evaluators and `scoring/reference.json`. This makes quality gains bought by extra optimization steps visible instead of rewarding them as pure method improvement.
- Updated the existing aggregate `scoring/scores.json` to use those same active metric names, after validation caught stale throughput keys.
- Added required `description` fields to every active metric in `scoring/reference.json`.
- Increased the `schedule_equivalence_max_abs` penalty coefficient from `-0.5` to `-0.7`, because the held-out distributed equivalence check is the strongest guard against an implementation that looks good under the visible static communication model but does not implement the paper's async Ladder computation.
- Updated missing-result handling in `eval/test/evaluate.py` so absent held-out methods receive penalties for the new metrics as well.

## Remaining Runtime Concerns

- The split still depends on method-produced artifacts (`train_metrics.json` and, for held-out communication checks, `distributed_overlap.json`). This is intentional for lightweight test execution, but the runner should verify that future methods emit the same fields or receive the missing-result penalties.
- The visible train quality slice uses validation NLL while the held-out test quality slice uses test perplexity from the artifact. This is the intended train/test metric split; the runner should watch for future methods that overfit validation while regressing on test.
- `scoring/TARGETS.md` still mentions `measured_token_per_sec_improvement_pct` as context, but this iteration's allowed edit scope excluded `TARGETS.md`. The active scoring schema and split evaluators no longer score that hardware-dependent metric.
