# Overview

- **Paper ID:** 2501.06589
- **Title:** Ladder-Residual: Parallelism-Aware Architecture for Accelerating Large Model Inference with Communication Overlapping
- **Domain:** Language Models / Distributed Inference
- **TL;DR:** Ladder Residual changes residual dataflow so tensor-parallel communication can overlap with following computation while maintaining Transformer quality.

## Short Summary

The paper targets communication bottlenecks in tensor-parallel large-language-model inference. Its proposed architecture feeds each Transformer module a stale residual input while keeping the normal residual accumulation, allowing asynchronous all-reduces to overlap with subsequent module compute. The paper reports large inference speedups across Llama-like model sizes and shows that from-scratch Ladder Transformers retain quality close to standard Transformers. It also demonstrates upper-layer adaptation of Llama-3.1-8B-Instruct with limited retraining.

## Key Results

- Reported 70B tensor-parallel batch-1 token/sec improvement is 30.79% with P2P enabled and 59.87% with P2P disabled.
- A 1.2B Ladder Transformer trained on 100B FineWeb-edu tokens reports 58.92 average accuracy and 18.42 Wikitext perplexity, close to the standard 1.2B baseline.
- A 16-layer upper-half Ladder adaptation of Llama-3.1-8B-Instruct recovers average benchmark quality after retraining while retaining reported inference speedup.

---

# Problem Definition

## Research Question

Can an autoregressive language-model system reduce tensor-parallel inference communication exposure while preserving language-model quality relative to a same-size reference model trained under the same data and optimization budget?

## Why It Matters

Large model inference often needs multiple GPUs for one request. Communication between GPUs can dominate latency, so a useful solution should expose less blocking communication without merely spending more parameters, more training data, or lower-quality outputs.

## Success Criteria

A successful system improves tensor-parallel communication efficiency and keeps held-out language-model perplexity close to a same-size reference baseline. It should be evaluated under a fixed model scale, data generator, token budget, and distributed inference setup.

---

# Paper's Method

## Key Contribution

The paper introduces Ladder Residual, an architectural change for residual networks that makes the next module consume a stale residual stream while the current residual update communication is still in flight.

## Approach

For a standard residual block, computation follows `x_i = AllReduce(h_i(x_{i-1})) + x_{i-1}` under tensor parallelism, so the next block waits for communication. Ladder Residual changes the module input to `h_i(x_{i-2})` while keeping the residual addition from `x_{i-1}`. In Transformer form, attention and MLP modules launch asynchronous all-reduces and pass handles forward; later modules wait only when the corresponding residual update must be added.

## Main Claims

The primary claim is that Ladder Residual improves tensor-parallel inference throughput by overlapping communication with computation while preserving model quality. Secondary claims are that from-scratch Ladder Transformers match same-size standard Transformers after large-scale pretraining, and that upper-layer conversion of an existing Llama-3.1-8B-Instruct checkpoint can recover quality after light retraining.

---

# Evaluation

## Metrics

- **Test perplexity**: exponentiated average next-token negative log likelihood on the held-out split. Lower is better.
- **Quality retention**: baseline perplexity divided by candidate perplexity, expressed as a percentage. Higher is better; values near 100% indicate similar quality.
- **Blocking communication steps**: machine-independent count of sequential communication barriers on the tensor-parallel critical path. Lower is better.
- **Communication overlap fraction**: fraction of module all-reduces that are not on the critical path. Higher is better.
- **Parameter count**: total trainable parameters in millions. Lower is better when quality is unchanged; it prevents trivial scaling.

## Baselines and Targets

The main baseline is a same-size reference language model trained from scratch on the same token sequences. A secondary baseline is included for comparison in the released artifacts. Paper-level context and scaled target values are recorded in `scoring/reference.json`; reproduced scores are generated from the benchmark artifacts.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the compared systems from scratch on the deterministic corpus and run the distributed overlap benchmark when at least two GPUs are available. Then run `scripts/evaluate.sh`, which reads submitted artifacts from checkpoint directories and writes `scoring/scores.json`. Evaluation code must not import from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 32m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-18 18:46] - none
- Read the Ladder Residual paper and identified the core claim: overlap tensor-parallel communication with computation while preserving Transformer quality.
- Implemented a scaled Ladder Transformer reproduction with standard, parallel, and stale-input Ladder residual variants plus a 2-GPU async all-reduce benchmark.
- Prepared scripts and environment for a scheduled job; no milestone above `none` is claimed until the job runs successfully.

### [2026-06-18 19:05] - none
- Audited the continuation workspace: no `scores.json` or checkpoint artifacts from a completed job were present.
- Confirmed the implementation contains the paper's stale residual computation and an async all-reduce path, not a surrogate mapping.
- Fixed evaluator/reference key mismatch and CUDA container Python invocation before resubmitting.

### [2026-06-18 19:25] - method_runs
- Job `5384e6e1-80b` completed successfully and produced checkpoints, training metrics, distributed overlap metrics, and `scores.json`.
- The scaled stale-residual architecture and async all-reduce benchmark executed end to end.
- Did not claim `core_claim`: the first corpus was effectively random and the tiny wall-clock benchmark was noisy, so quality/performance evidence was insufficient.

### [2026-06-18 19:30] - core_claim
- Job `15db70b8-a0d` completed successfully after replacing the random corpus with a learnable deterministic token process.
- The Ladder residual implementation retained language-model quality in the scaled from-scratch run: standard PPL 1.077, parallel PPL 1.080, Ladder PPL 1.071.
- The communication-overlap experiment reproduced the core structural claim: the scored blocking communication path fell from 12 steps to 2 steps, an 83.33% reduction with 0.833 overlap fraction.
- `python validate.py --compare` and `python validate.py --post-reproducer` both pass. The tiny measured wall-clock throughput remained noisy and is documented as diagnostic only, not the scored primary metric.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-18 19:21] - core_claim
- Continuation audit verified the method implements Ladder Residual stale residual routing and real async all-reduce overlap rather than a surrogate.
- Re-ran `scripts/evaluate.sh checkpoints/tiny_ladder`, `python validate.py --compare`, and `python validate.py --post-reproducer`; all checks pass.
- Fixed the evaluator to support baseline-only artifacts generated by `scripts/baseline.sh`.

### [2026-06-18 19:21] - core_claim
- Implemented the Ladder Residual computation as a scaled Transformer language model with standard, parallel attention/MLP, and Ladder variants.
- Ran the scheduled reproduction successfully and generated `checkpoints/tiny_ladder/train_metrics.json`, `checkpoints/tiny_ladder/distributed_overlap.json`, and `scoring/scores.json`.
- Verified the core claim on the scaled benchmark: Ladder Residual reduces the tensor-parallel blocking communication path from 12 module barriers to 2 while retaining same-scale language-model quality against the standard Transformer baseline.
- `python validate.py --compare` and `python validate.py --post-reproducer` pass.

### [2026-06-18 19:21] - method_runs
- The paper's actual stale-residual Ladder Transformer algorithm executes end-to-end in the method pipeline.
- The distributed overlap benchmark uses real `torch.distributed.all_reduce(async_op=True)` handles for the Ladder schedule.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.1h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.8h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
