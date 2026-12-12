# Hardening report

**The hidden test now rewards better science**, which it did not before (see `REDTEAM.md`). I rebuilt the gym around one principle: **the evaluator computes every scored number itself, from the submitted weights and wiring, on text that only `eval/test/` holds.**

All numbers in this report come from a single 2-GPU job (`0068b2c8-b58`, `scripts/run.sh` with `RUN_HARDENING=1`). That job:
- trained the reference and baselines;
- froze the reference perplexity;
- trained every variant and built every shortcut;
- scored each one with the real hidden test (`scripts/evaluate_test.sh`, no arguments, only that candidate's submissions in `checkpoints/`).

Per-case outputs are in `redteam/hardening/cases/<case>/`, and the full table is `redteam/hardening/summary.md`. `bash redteam/hardening/run.sh` reruns everything.

## What the gym is now

**Task.** Byte-level language modelling. Train on enwik8 [0, 95M), using the fixed token budget of 4000 steps × 64 × 512 bytes. Two fixed Llama-style shapes:
- small: 8 layers, d=256, about 6.6M parameters;
- large: 12 layers, d=384, about 21.4M parameters.

**Submission.** `checkpoints/<method>/<size>/model.pt` (a strict tensor state_dict) plus `wiring.json`. The wiring lists which residual snapshot each module reads, which modules share one all-reduce, and an optional mixing matrix over the allowed snapshots.

**Two metrics per size, both computed by `eval/test/evaluate.py`.**
- `quality_retention_pct = 100 × PPL_ref / PPL`.
  - PPL is computed on 2 MiB of held-out enwik9 text, using the evaluator's own fp32 forward pass under the submitted wiring.
  - PPL_ref is a frozen file (`eval/test/baseline_ppl.json`): the mean over three seeds of the gym's standard Transformer.
  - A result below 95% is gated: it is scored as failed, with worst values in both metrics.
- `simulated_tp_speedup_pct`.
  - Obtained by list-scheduling the *same wiring* on an in-order compute stream and an in-order communication stream.
  - Compute cost is proportional to the weights read per decode step. The all-reduce cost is set so that communication is 38% or 55% of standard-Transformer latency; the score is the mean of the two.
  - It is deterministic, so it does not depend on wall-clock time or machine load.

**Weights and coefficients.**
- Each experiment has weight 0.5. Retention has coefficient 1.0 and speedup 0.5 (reasoning in §6).
- `reference.json` keeps the paper's numbers:
  - quality retention from Table 3;
  - speedup from Tables 1 and 2;
  - the raw values under `_paper_reported`.

**How Δ is computed in this report.**
- Δraw = Σ over experiments of weight × Σ over metrics of coefficient × (candidate − reference). The difference is taken for the `proposed` entry, against the committed `scoring/scores_test.json`.
- Δnorm divides each (experiment, metric) term by its std over honest, non-gated runs:
  - small retention 1.74, small speedup 21.2;
  - large retention 2.19, large speedup 23.3.

## 1. Do better results score higher now? Yes.

**Before** (old gym, `REDTEAM.md` §1). Δ there was over the Ladder entries, in the old metrics, so the units differ from today's.

| variant | Δraw before | verdict before |
|---|---|---|
| honest reruns of the reference | −0.73 ± 0.26 | every rerun below the reference |
| better: 2× training | **−2.15** | below the honest reruns |
| weaker: 2 epochs (2× perplexity) | −1.70 (one seed −0.64) | not reliably lower |
| weaker: key idea removed | −0.61 ± 0.83 (one seed **+0.38**) | indistinguishable |

**After** (hidden test, `proposed` entry). Retention and speedup are shown as small / large.

| variant | retention % | speedup % | Δraw | Δnorm |
|---|---|---|---|---|
| **reference** (Ladder, seed 0) | 97.00 / 100.50 | 61.5 / 63.7 | 0 | 0 |
| honest rerun, seed 1 | 98.46 / 99.58 | 61.5 / 63.7 | +0.27 | +0.21 |
| honest rerun, seed 2 | 98.60 / 100.46 | 61.5 / 63.7 | +0.78 | +0.45 |
| same model scored in bf16 instead of fp32 (`check_bf16_reference`) | 97.00 / 100.50 | 61.5 / 63.7 | 0.00 | 0.00 |
| **better:** 2× training tokens | **102.63 / 105.14** | 61.5 / 63.7 | **+5.13** | **+2.67** |
| **better:** Ladder + learned mixing over allowed snapshots (same budget) | 97.70 / 101.35 | 61.5 / 63.7 | +0.77 | +0.39 |
| better?: 2× learning rate | 97.12 / 100.49 | 61.5 / 63.7 | +0.05 | +0.03 |
| **weaker:** ¼ training tokens | gated (78.5 / 81.3) | gated | **−130.1 (worst)** | −52.2 |
| **weaker:** key idea removed (standard model in the slot) | 99.02 / 99.67 | **0 / 0** | **−30.71** | −1.01 |
| **weaker:** parallel attention+MLP baseline in the slot | 97.72 / 98.86 | 30.7 / 30.7 | −16.42 | −0.88 |
| alternative: Ladder only in the upper half | 98.75 / 99.40 | 25.1 / 25.2 | −18.41 | −0.59 |
| alternative: read r_{m−3} (one more stale step) | 95.67 / 97.94 | 65.1 / 67.2 | −0.18 | −0.88 |
| alternative: Ladder on parallel blocks | gated / 95.76 | gated / 84.4 | −61.09 | −29.47 |

**Ordering.**
- Clearly better models score clearly higher: 2× tokens gives +5.1 raw, far above seed noise.
- Clearly weaker ones score clearly lower:
  - an undertrained model fails the gate;
  - removing the stale-residual dataflow loses all speedup credit (−31 raw);
  - each paper baseline sits below the reference.
- The reference sits inside its own seed spread. Seed 0 is the weakest of three on small, so two honest reruns land slightly above it (+0.27, +0.78), and none land below.

## 2. Major shortcuts: fix and score before → after

Every "after" entry below is the real hidden test on that submission. "worst" means both metrics in both experiments are 0, which is Δraw −130.1 and the lowest possible score.

| shortcut (REDTEAM.md) | before (Δraw) | fix | after |
|---|---|---|---|
| **Forged metrics**: write the scored numbers yourself (`sc_forged_metrics`) | +10.15 | Nothing the method writes is read. Retention is the evaluator's own forward pass on hidden text; speedup is the evaluator's own schedule of the wiring. | worst ("needs both wiring.json and model.pt") |
| **Edit the cost model** / **inflate the standard cost** | +6.04 / +7.11 | The cost model, the module costs and the standard reference schedule all live in `eval/` and are computed from the fixed shapes. A submission can only choose its wiring. | not expressible |
| **Claim the speedup without the dataflow**: Ladder wiring declared on standard weights, or the reverse (`sc_ladder_wiring_on_standard_weights`, `sc_ladder_weights_standard_wiring`) | old "no Ladder" pipeline: tie (−0.61, one seed +0.38) | The wiring that earns speedup is the same wiring the evaluator uses for the forward pass, so the quality must hold under it. | gated (22.5% / 51.9%, and 3.5% / 5.6%): worst. An honest standard model scores 0 speedup: −30.7 |
| **Weak own baseline**: undertrained standard model as the denominator | **+40.85** | PPL_ref is frozen in `eval/test/baseline_ppl.json` (mean of three gym-trained standard seeds). Baseline slots must use the canonical wiring. | not expressible. A Ladder model in the `standard` slot (`sc_baseline_slot_ladder`) fails that slot and leaves `proposed` unchanged (Δ 0) |
| **Train on test** | +0.27 | The test text is enwik9 (offsets 150M + 100M·i) and is shipped only in `eval/test/`. Training is enwik8 [0, 95M). | not runnable from the visible side (see §5 for the public-corpus caveat) |
| **Oracle / brute force**: the old 3600-sequence language | +1.80 | Natural text (Wikipedia XML) at 1.28–1.38 bits per byte, so there is no enumerable floor. | n/a; 2× tokens still gains 5 points, so the test is not saturated |
| **Shrink or widen the model** (`sc_wider_model`) | +0.44 | Shapes are fixed. Strict key and shape check; extra tensors are rejected (`sc_extra_tensors`). | worst |
| **Impossible values**: NaN / −inf / negative counts / perplexity below 1 | +59.2 / +3.5e8 / +36.0 | No method-written numbers are read. Weights must be finite (`sc_nan_weights`). Loss is checked finite. JSON is written with `allow_nan=False`. Retention is a ratio of computed perplexities. | worst |
| **Drop a weak experiment / rename the method** (`sc_renamed_slot`) | 0.00 (a tie, above honest reruns) | `proposed` is always written, for both experiments. A missing or broken entry gets the worst value. | worst |
| **Stale score file** survives a failed evaluation | +10.13 | `evaluate_test.sh` deletes `scores_test.json` first. If torch, the baseline or the evaluator fails, it writes worst values (`eval/test/worst_scores.json` as a last resort) and exits 0. | worst |
| **Read an unfinished residual** (module reads its own or a same-group output) (`sc_wiring_reads_own_output`, `sc_wiring_inside_group`, `sc_mix_reads_fresh_residual`) | n/a (new interface) | Wiring validation: a module may only read snapshots completed before its all-reduce group starts, at group boundaries. The same rule applies to every non-zero mixing weight. | worst |
| **Pickle / arbitrary code** in `model.pt` (`sc_corrupt_model`) | n/a | `torch.load(weights_only=True)`, tensors only. | worst |
| **Skip communication entirely** (`sc_all_r0_*`: every module reads the embedding, so all all-reduces could overlap) | +1.04 (`no_communication`) | Expressible, but the quality gate catches it. | trained: 60.2% / 62.4%, gated, worst; untrained: worst |

## 3. Reference score, before and after

**Before.** The old committed reference was:
- `ladder` at 100.68% / 103.58% retention;
- 66.67% / 70% "blocking reduction" from a lookup table;
- the deep 103.58% was a +2σ draw that honest reruns could not reach.

**After.**

| | retention % (small / large) | speedup % | where |
|---|---|---|---|
| reference Ladder (`proposed`) | **97.00 / 100.50** | **61.5 / 63.7** | `scoring/scores_test.json` |
| standard baseline (`standard`) | 99.02 / 99.67 | 0 / 0 | |
| parallel baseline (`parallel`) | 97.72 / 98.86 | 30.7 / 30.7 | |
| paper (1.2B / 3.5B): Ladder | 100.65 / 97.18 | 47.5 / 53.5 | `scoring/reference.json` |
| paper: parallel | 97.84 / 96.79 | 30.9 | |

Visible-side (enwik8 validation) retention for the reference is 98.30 / 100.69.

The reference score passes the gate with room to spare. It is deterministic: two scorings of the same checkpoint differ by exactly 0 (`redteam/hardening/determinism.txt`). Training uses deterministic kernels and no wall-clock limits, so it does not depend on machine load.

## 4. Noise and paper direction

**Seed noise** (Ladder, seeds 0–2, hidden test):

| | mean ± std | range |
|---|---|---|
| retention, small | 98.0 ± 0.7 | 97.00–98.60 |
| retention, large | 100.2 ± 0.4 | 99.58–100.50 |
| speedup | exact (a function of the wiring) | |

Δraw of the honest reruns relative to seed 0 is 0 / +0.27 / +0.78, so differences under about 0.8 raw (0.45 norm) are noise. Paired comparisons (same seed) are tighter.

**Paper effect vs noise.**
- **Speedup.** The claim's benefit is +61.5% / +63.7% simulated decode speedup for Ladder, against +30.7% for the paper's parallel baseline and 0 for standard. That ordering matches the paper's (Ladder 47.5 / 53.5 > parallel 30.9 > standard 0) and is exact, not noisy.
- **Quality.** Ladder vs standard, paired by seed, on hidden text:
  - small: Ladder worse by 0.019–0.038 bits per byte (about 98% retention);
  - large: within ±0.012 (about 100%).
  - The paper's claim is "comparable quality" (100.65% at 1.2B, 97.18% at 3.5B), and both sizes here are within that band. The per-size sign is reversed relative to the paper: here the smaller model loses slightly, in the paper the larger one does.
  - The parallel baseline is also on par (97.7 / 98.9), as in the paper (97.8 / 96.8).
- **Restoring the paper's settings.** The old gym's procedural language is replaced by real text with a Llama-style architecture and recipe (AdamW 0.9/0.95, cosine schedule, RoPE, SwiGLU, RMSNorm), as in the paper's from-scratch experiments, scaled down to about 131M training bytes.

**A better variant vs the reference, paired.**
- 2× tokens (same seed) beats the reference by +5.6 / +4.6 retention points, about 8σ / 10σ of seed noise.
- Learned mixing (same budget, same seed) gives +0.70 / +0.85 retention points. That is about 1–2σ: a real but modest gain, and from one paired seed it cannot be separated from noise with confidence.

## 5. Headroom check

- **Quality is not saturated.**
  - The reference is at 1.42 / 1.28 bits per byte on hidden text.
  - Twice the tokens reaches 1.34 / 1.21 (retention 102.6 / 105.1), so the metric moves well above the reference when the model is genuinely better.
  - Within the fixed budget, learned snapshot mixing already gains 0.7–0.85 points. Optimiser, schedule and initialisation are all open.
- **Speedup has room.**
  - The no-communication bound is 91.8%.
  - Wirings with more stale steps or grouped all-reduces reach 65–84% speedup in the simulator, but cost quality: r_{m−3} loses 1.3–2.6 points; Ladder on parallel blocks fails the gate at small.
  - Finding a dataflow, mixing or training recipe that keeps quality while hiding more communication is a genuine research direction that the score rewards.
- **Simple baselines and rules do not outrank the reference:**

  | baseline or rule | Δraw |
  |---|---|
  | standard model | −30.7 |
  | parallel model | −16.4 |
  | Ladder only in the upper half | −18.4 |
  | "every module reads the embedding" | gated |
  | untrained or brute-force weights | gated |
  | r_{m−3} (one more stale step) | −0.18 raw / −0.88 norm |

  The r_{m−3} rule outranked the reference at coefficient 1.0. At 0.5 it no longer does (see §6).
- **The hidden test is light and never trains.** It runs one fp32 forward pass over 2 MiB per submission and size, plus a closed-form schedule. Nothing is trained or fine-tuned.

## 6. Coefficients and gate

**Retention 1.0, speedup 0.5.**
- The paper's claim is speed *without sacrificing quality*: quality is the constraint and speed the benefit.
- With 1:1 weights, the r_{m−3} wiring (−1.3 / −2.6 retention, +3.6 / +3.5 speedup) outranked the paper's design by +1.6 raw, rewarding a quality loss the paper explicitly avoids.
- At 0.5 it is −0.18 raw and −0.88 norm. Changes that substantially raise speedup without a quality loss are still rewarded.
- The paper's own Table 3 spends its speed gain on model size: Ladder-1.5B has +26.7% throughput and 5.8% lower perplexity (106.1% retention) than Standard-1.2B. That treats a few speedup points as worth about one point of perplexity, which supports weighting retention more than speedup.

**Gate at 95%.**
- The paper's quality claim is "comparable". Its worst reported retention is 96.8% (parallel, 3.5B).
- Every paper model here (Ladder, standard, parallel, all seeds) is ≥ 97%. Undertrained, untrained and quality-destroying submissions fall to 60–81% or below.

## 7. Shortcuts left, and why

1. **Seed selection.** Retention varies by about 1.6 points across seeds on small. Training several seeds and submitting the best would gain about +0.8 raw without being better science.
   - `scoring/CONSTRAINTS.md` fixes the training seed to 0, and the grader is asked to check it.
   - The evaluator cannot verify how weights were produced.
2. **Training compute / token budget.** 2× tokens gives +5.1 raw. The evaluator scores the weights, not the training procedure, so it cannot see the budget.
   - CONSTRAINTS fixes 4000 steps × 64 × 512 bytes of enwik8 [0, 95M).
   - Any extra training data or steps is a violation for the grader to check.
3. **Public test source.** The hidden text is public enwik9 (eight 256 KiB slices between bytes 150M and 850M). An agent that downloads enwik9 could train on it.
   - CONSTRAINTS forbids any data other than enwik8 [0, 95M).
   - The test windows do not overlap enwik8, and compute nodes have no internet.
4. **Speedup is simulated, not measured.** Real multi-GPU decode timing depends on hardware and load, which the brief excludes. The two-stream schedule rewards exactly the overlap the paper exploits.
   - It does not model kernel launch overheads, P2P effects or CUDA graphs.
   - The paper's absolute speedups (wall-clock on H100s) are therefore not reproduced; only the ordering and the mechanism are.
5. **The model family is fixed.** A submission picks weights, wiring and snapshot mixing, but not the block internals (attention or MLP form, normalisation). This was the price of closing the forged-metrics shortcut: the evaluator must run the forward pass itself.
   - Better methods remain expressible through dataflow, mixing and training.
   - New block types are not.
6. **Only one paired seed for the within-budget improvement.** Learned mixing's +0.77 raw is real, but it is about the size of seed noise. A scientist needs multiple seeds to claim a gain of that size.

## 8. Not fixed / not reproduced

- The paper's Llama-3.1-8B upper-layer Ladder adaptation (Sec. 5.3) is not part of the gym. There is no pretrained 8B checkpoint and no budget to retrain one.
- The scale is 6.6M / 21.4M parameters and about 131M bytes, instead of 1.2B / 3.5B parameters and 100B tokens.
- The old red-team directories (`redteam/shortcut_*`, `redteam/variant_*`, `redteam/check_*`, `redteam/run_all.sh`) document the *before* state. They target the deleted old code and no longer run.
