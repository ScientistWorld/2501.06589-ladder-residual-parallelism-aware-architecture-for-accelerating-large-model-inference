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

### [2026-12-12] - core_claim_plus (hardening)
- Rebuilt the gym:
  - real text (enwik8 training, unseen enwik9 slices for the hidden test);
  - Llama-style from-scratch training at two fixed sizes (6.6M, 21.4M) under a fixed token budget;
  - an evaluator that computes quality (its own forward pass vs a frozen three-seed standard reference) and simulated tensor-parallel speedup (a two-stream schedule of the submitted dataflow) itself.
- Job `0068b2c8-b58`: on the hidden test, Ladder scores 97.0 / 100.5% retention and 61.5 / 63.7% speedup; parallel 97.7 / 98.9% and 30.7%; standard 99.0 / 99.7% and 0%.
  - This is the paper's ordering: Ladder speedup > parallel > standard, at comparable quality.
- Better variants score higher and weaker ones lower. Every major shortcut from REDTEAM.md now scores worst or is not expressible. See `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
