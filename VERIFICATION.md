# Verification Report

## Initial Assessment

The workspace entered verification at `core_claim_plus`. The claimed milestone was justified: the method implementation contains the paper's actual communication-overlap architecture at scaled size, completed GPU jobs had produced artifacts, and `validate.py --compare` plus `validate.py --post-reproducer` passed.

## Issues Found

- **Critical**: `scripts/evaluate.sh` used `eval/evaluate_ladder.py`, which still emitted an obsolete hardware-dependent token/sec improvement field and omitted active constraint metrics from `reference.json`. The checked-in `scores.json` was valid, but rerunning the reusable evaluator would have produced a mismatched schema.
- **Minor**: Some method-agnostic and method-safe documentation named implementation-specific architecture details that from-scratch agents should not receive.
- **Minor**: Generated scheduler job logs under `jobs/` were tracked even though they are ignored build/run artifacts.

## Fixes Applied

- Updated `eval/evaluate_ladder.py` so standalone evaluation writes the active score schema: `allreduce_count_preservation_pct`, `schedule_equivalence_max_abs`, and `training_step_count_K`, with no scored or emitted wall-clock throughput metric.
- Reworded `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to preserve the problem statement and constraints without leaking the paper-specific method.
- Removed tracked `jobs/` artifacts from the repository.
- Regenerated `scoring/scores.json` with `bash scripts/evaluate.sh checkpoints/tiny_ladder checkpoints/tiny_ladder_deep`.
- Re-ran `python validate.py --compare` and `python validate.py --post-reproducer`; both passed.

## Final Judgment

The workspace is ready to serve as a scaled research gym. Improve-mode agents can build on the reproduced method and from-scratch agents can use the method-agnostic problem, data, and evaluation contract. The main limitation is that the benchmark uses a deterministic procedural corpus and scaled model sizes rather than the paper's full FineWeb-edu and H100-scale setup.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled procedural-data reproduction rather than full-scale paper training and serving.
