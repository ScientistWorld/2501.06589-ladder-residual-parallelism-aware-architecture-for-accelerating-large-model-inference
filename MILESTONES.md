# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-18 19:10] - method_runs
- Implemented the Ladder Residual stale-input Transformer variant and standard/parallel baselines.
- Completed a scheduled job that trained the scaled variants and wrote evaluation artifacts.

### [2026-06-18 19:20] - core_claim
- Completed a two-GPU scheduled job with real async `torch.distributed.all_reduce` calls.
- Scored both sides of the central claim: reduced blocking tensor-parallel communication and retained language-model quality versus a same-size standard Transformer.
- `python validate.py --compare` and `python validate.py --post-reproducer` passed on generated artifacts.

### [2026-06-18 19:31] - core_claim
- Fixed the distributed async Ladder benchmark schedule so it drains the two-module-old residual update before computing the next module, matching the trained Ladder forward pass.
- Added an async-vs-direct Ladder equivalence check and prepared an additional 8-layer setting for a `core_claim_plus` job.

### [2026-06-18 20:06] - core_claim_plus
- Job `ed6f7cd4-5d3` completed successfully on two GPUs with the fixed async Ladder schedule.
- Reproduced the core overlap and quality-retention claim on both the 6-layer tiny setting and an additional 8-layer setting.
- `python validate.py --compare` and `python validate.py --post-reproducer` passed on the generated four-experiment score file.

### [2026-06-18 20:20] - core_claim_plus
- Hardened the evaluator so missing distributed overlap artifacts are penalized instead of receiving a zero equivalence error.
- Added raw perplexity to quality scoring and clarified all communication-preservation and training-budget constraints.
- `python validate.py --compare`, `python validate.py --post-reproducer`, and `python validate.py --post-design` pass.

### [2026-06-18 20:24] - core_claim_plus
- Completed final verification of folder structure, scoring, method-agnostic docs, train/test evaluators, and reusable scripts.
- Added explicit notes documenting that `reference.json` uses scaled runnable gym targets rather than literal full-scale paper table values.
- `scripts/evaluate.sh` works standalone, and full `scores.json` was restored with both reproduced artifact directories before validation.

## Stop Justification
- Completed at milestone `core_claim_plus`.
