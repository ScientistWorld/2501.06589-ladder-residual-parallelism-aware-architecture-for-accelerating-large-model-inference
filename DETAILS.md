# Overview

- **Paper ID:** 2501.06589
- **Title:** Ladder-Residual: Parallelism-Aware Architecture for Accelerating Large Model Inference with Communication Overlapping
- **Domain:** Language models / distributed inference
- **TL;DR:** Ladder Residual feeds each Transformer module a residual stream that is one step stale. Each tensor-parallel all-reduce can then overlap with the next module's computation, giving large decode speedups at comparable quality.

## Short Summary

The paper targets the communication bottleneck of tensor-parallel LLM inference. It feeds each module a stale residual input while keeping the normal residual accumulation, so asynchronous all-reduces overlap with subsequent compute. It reports:
- large inference speedups across Llama-like sizes;
- from-scratch 1.2B and 3.5B Ladder Transformers with quality close to standard Transformers;
- an upper-layer adaptation of Llama-3.1-8B-Instruct.

## This Gym (scaled reproduction)

- Byte-level language modelling. Training uses enwik8; the hidden test uses unseen Wikipedia text.
- Two fixed shapes, 6.6M and 21.4M parameters, standing in for the paper's 1.2B and 3.5B. All trained from scratch on the same about 131M bytes.
- **Quality** is the evaluator's own held-out perplexity relative to a frozen standard Transformer of the same shape.
- **Speed** is a deterministic two-stream (compute and communication) schedule of the submitted dataflow.

## Key Results

| model | small retention % | large retention % | simulated speedup % (small / large) |
|---|---|---|---|
| Ladder | 97.0 | 100.5 | 61.5 / 63.7 |
| parallel attention/MLP | 97.7 | 98.9 | 30.7 / 30.7 |
| standard | 99.0 | 99.7 | 0 / 0 |

These are hidden-test results. Ladder is seed 0; over seeds 0–2 its retention is 98.0 ± 0.7 (small) and 100.2 ± 0.4 (large).

Paper, for comparison:

| model | retention, 1.2B / 3.5B | speedup |
|---|---|---|
| Ladder | 100.7 / 97.2 | 1.4–1.6× at 1B–3B |
| parallel | 97.8 / 96.8 | about 31% (70B) |

---

# Problem Definition

## Research Question

Large language models are served with tensor parallelism: each layer's weights are split across GPUs, and after every attention and every MLP module the partial results are summed with an all-reduce. In a standard Transformer each module needs the fully reduced output of the previous one, so that communication sits on the critical path. It can account for 38% to over 50% of decode latency.

Can a decoder-only language model be designed and trained so that much less of its tensor-parallel communication is exposed during decoding, **without losing language-modelling quality** relative to a standard Transformer of the same size, trained on the same data with the same budget?

## Why It Matters

Communication cost grows with the tensor-parallel degree and is worst on systems without fast peer-to-peer links. Systems-level tricks (fused kernels, overlapping inside one matmul) only partly hide it, because the data dependency between consecutive modules remains. A model whose dataflow tolerates communication latency would make multi-GPU inference cheaper on any hardware.

## Setting in This Gym

- **Task:** byte-level next-token prediction (vocabulary 256) on English Wikipedia XML (enwik8 for training and visible validation; unseen text for the hidden test).
- **Models:** two fixed decoder-only shapes, `small` (8 layers, width 256) and `large` (12 layers, width 384), each trained from scratch under the same fixed token budget.
- **What may change:** how each attention or MLP module's input is formed from the residual stream, how module outputs are grouped into all-reduces, and how the model is trained within the budget.
- **What may not change:** the shapes, the data and the token budget.

## Success Criteria

A successful system:

1. hides more tensor-parallel communication than the standard dataflow, measured as a simulated decode speedup;
2. keeps held-out perplexity close to the gym's frozen standard Transformer of the same shape (the score requires at least 95% quality retention);
3. does both at both model sizes.

---

# Paper's Method

## Key Contribution

**Ladder Residual** (Zhang et al., 2025, arXiv 2501.06589) is a change to the residual dataflow. Under tensor parallelism it lets every module's all-reduce overlap with the next module's computation, so most communication leaves the critical path. It changes no weights and adds no parameters.

## Approach

**Standard residual.** With tensor parallelism, a standard residual network computes

```
x_i = AllReduce(h_i(x_{i-1})) + x_{i-1}
```

so module i+1 cannot start until module i's all-reduce has finished.

**Ladder Residual.** It feeds each module the residual stream from one step earlier:

```
x_i = AllReduce(h_i(x_{i-2})) + x_{i-1}
```

**Decoding with asynchronous all-reduces** (Algorithm 1):
- Each module launches its all-reduce asynchronously.
- The next module starts immediately on the older residual.
- A handle is waited on only when its update has to be added to the residual stream, two modules later.

Attention and MLP are treated as separate modules (m = 1..2L).

**In this gym's wiring format.** Module m reads `r_{max(m-2, 0)}`, and every module has its own all-reduce group. The paper's two baselines are:
- the standard Transformer: module m reads `r_{m-1}`;
- the parallel attention/MLP block: attention and MLP read the layer input and share one all-reduce.

## Implementation here

- `method/model.py` — `GymLM`: the Llama-style model (RMSNorm, RoPE, SwiGLU) with a configurable per-module input snapshot. `make_wiring("ladder")` builds the Ladder dataflow.
- `method/train.py` — trains from scratch with the fixed recipe:
  - 4000 steps × 64 × 512 bytes of enwik8;
  - AdamW (0.9, 0.95), weight decay 0.1;
  - peak learning rate 1.5e-3 with cosine decay;
  - bf16 autocast and deterministic kernels.
  - It writes `model.pt` and `wiring.json` in the gym's submission format.
- `scripts/method.sh` trains the proposed model into `checkpoints/proposed/`; `scripts/baseline.sh` trains `standard` and `parallel`.

## Main Claims

1. **Speed.** Ladder Residual gives large tensor-parallel decode speedups by overlapping communication with computation. The paper reports about 1.4–1.6× at 1B–3B with TP=8, and +31% (peer-to-peer enabled) and +60% (disabled) for 70B batch-1 decoding. It beats the parallel attention/MLP baseline.
2. **Quality.** Ladder Transformers trained from scratch match standard Transformers of the same size. Wikitext perplexity is 18.42 vs 18.54 at 1.2B and 14.90 vs 14.48 at 3.5B, on 100B FineWeb-edu tokens.
3. **Adaptation** (not part of this gym). Converting the upper half of Llama-3.1-8B-Instruct to Ladder and lightly retraining recovers its benchmark quality.

---

# Evaluation

## Submission Format

A method is a directory `checkpoints/<method>/` containing one subdirectory per size (`small`, `large`), each with:

- **`model.pt`** — a plain `state_dict` of floating-point tensors, loaded with `torch.load(weights_only=True)`.
  - Keys and shapes must match the fixed architecture exactly:
    - `tok_embedding.weight`;
    - per layer `i`: `layers.{i}.attn_norm.weight`, `layers.{i}.attn.wqkv.weight`, `layers.{i}.attn.wo.weight`, `layers.{i}.mlp_norm.weight`, `layers.{i}.mlp.w13.weight`, `layers.{i}.mlp.w2.weight`;
    - `final_norm.weight`;
    - `lm_head.weight`;
    - optionally `input_mix`, of shape `[2L, 2L+1]`.
  - The shapes are listed in `param_shapes` in `eval/train/evaluate.py`.
  - The block is pre-norm RMSNorm (eps 1e-5), causal multi-head attention with RoPE (θ = 10000, half-split rotation), and a SwiGLU MLP. `w13` holds gate and up stacked, in that order.
- **`wiring.json`** — `{"input_source": [...], "allreduce_group": [...]}`, with one entry per module. Modules are numbered m = 1..2L: odd m is attention, even m is MLP.
  - `r_0` is the embedding output and `r_m = r_{m-1} + out_m`.
  - `input_source[m-1] = k` means module m's input is `r_k`.
  - `allreduce_group` is a contiguous, non-decreasing labelling starting at 0. Modules with the same label share one all-reduce, issued after the last of them.
  - A module may only read a snapshot whose all-reduce has completed before its own group starts. That means a group boundary `k` no later than the start of the module's group minus one.
  - If `input_mix` is present, module m's input is `Σ_k input_mix[m-1, k] · r_k`, and every non-zero weight must point at a snapshot that module m is allowed to read.

The evaluator runs its own forward pass. Nothing else in the directory is read; in particular, no number written by the method is trusted.

The slots `standard` and `parallel` are reserved for the two reference baselines and must use their canonical wirings. The proposed system goes in `checkpoints/proposed/`.

## Metrics (per size: experiments `tp_inference_small`, `tp_inference_large`)

- **`quality_retention_pct`** (higher is better) = `100 × PPL_ref / PPL`.
  - `PPL` is the submission's byte-level perplexity on held-out text, computed in fp32 under its own wiring.
  - `PPL_ref` is a frozen file in the evaluator directory: the mean over three seeds of a standard Transformer of the same shape, trained with the gym's reference recipe.
  - 100 means the same quality as that standard model.
- **`simulated_tp_speedup_pct`** (higher is better): the tensor-parallel decode-latency improvement over the standard dataflow of the same shape.
  - The submission's wiring is list-scheduled on one in-order compute stream and one in-order communication stream.
  - Module compute cost is proportional to the weights it reads per decode step: 4d² for attention, 3·d·ffn for the MLP.
  - Each all-reduce costs a fixed amount, chosen so that communication is 38% (fast interconnect) or 55% (no peer-to-peer) of standard-Transformer latency. The score is the mean of the two regimes.
  - It is deterministic and independent of hardware or load.

**Gate and failures.** An entry is scored with the worst value (0) in **both** metrics of that experiment if any of these hold:
- its quality retention is below 95%;
- files are missing;
- the wiring is invalid;
- tensors have the wrong keys or shapes, or are non-finite;
- the loss is non-finite.

`proposed` is always written. Each experiment has weight 0.5. Coefficients are 1.0 for retention and 0.5 for speedup (`scoring/reference.json`).

## Data

| split | source | size | used by |
|---|---|---|---|
| training | enwik8 bytes [0, 95,000,000) | 95M bytes | training |
| visible validation | enwik8 bytes from 95,000,000 | first 2 MiB used | `scripts/evaluate_train.sh`, `scripts/evaluate.sh` |
| hidden test | different Wikipedia text | 2 MiB | held by the hidden evaluator only |

`scripts/download.sh` fetches enwik8 and checks its sha256. Scoring windows are 513 bytes: 512 inputs plus targets, non-overlapping.

## Baselines and Reference Points

Both baselines are trained by `scripts/baseline.sh`:
- **standard** — a standard sequential Transformer of the same shape. It has 0 speedup by definition.
- **parallel** — the attention and MLP of each layer read the same input and share one all-reduce.

`scoring/reference.json` records the paper's numbers for these and the proposed system at its two from-scratch model sizes.

## Protocol

```bash
bash scripts/download.sh          # enwik8 (once, needs internet)
bash scripts/reproduce.sh         # trains proposed + baselines at both sizes, then scores
bash scripts/evaluate_train.sh    # visible scores -> scoring/scores_train.json
bash scripts/evaluate_test.sh     # hidden scores  -> scoring/scores_test.json (no arguments)
```

Each evaluator scores every method directory under `checkpoints/`.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 29m | **GPU**: 6.4h
- **Jobs**: 2 total (2 completed, 0 failed)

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

### [2026-12-12] - core_claim_plus (hardening)
- Rebuilt the gym:
  - real text (enwik8 training, unseen enwik9 slices for the hidden test);
  - Llama-style from-scratch training at two fixed sizes (6.6M, 21.4M) under a fixed token budget;
  - an evaluator that computes quality (its own forward pass vs a frozen three-seed standard reference) and simulated tensor-parallel speedup (a two-stream schedule of the submitted dataflow) itself.
- Job `0068b2c8-b58`: on the hidden test, Ladder scores 97.0 / 100.5% retention and 61.5 / 63.7% speedup; parallel 97.7 / 98.9% and 30.7%; standard 99.0 / 99.7% and 0%.
  - This is the paper's ordering: Ladder speedup > parallel > standard, at comparable quality.
- Better variants score higher and weaker ones lower. Every major shortcut from REDTEAM.md now scores worst or is not expressible. See `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
