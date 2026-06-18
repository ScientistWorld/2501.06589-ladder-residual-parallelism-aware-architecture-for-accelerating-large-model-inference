# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Not stopped. A follow-up job is being submitted to test the additional setting.
