> **Status (2026-12-12):** this audit describes the *previous* gym (procedural data, method-written metrics). Every issue below was addressed by the rebuild documented in `HARDENING.md`, which also gives before/after scores. The scripts under `redteam/shortcut_*`, `redteam/variant_*` and `redteam/check_*` target the deleted old code and are kept only as a record.

# Red-team audit: does this gym reward better research?

**Short answer: no.** The hidden test (`scripts/evaluate_test.sh` → `eval/test/evaluate.py`) computes nothing itself. It has no hidden data, does not load a model, and runs no communication measurement. Every scored number is read from two JSON files that the agent's own code writes:

- `checkpoints/<dir>/train_metrics.json`: test perplexity, parameter count, step count and the communication counters;
- `checkpoints/<dir>/distributed_overlap.json`: the communication counters and the equivalence error.

On top of that:
- The communication counters come from a lookup table in `method/ladder_transformer.py::communication_cost_model`, keyed on the variant *name*.
- Quality retention is computed against a standard baseline that the agent trains itself in the same run.
- Training is not reproducible on the GPU. Two identical models differ by up to about 3.6 points of retention.
- The language-model task is a 3600-sequence procedural language that saturates.

As a result, genuinely better models score *below* the reference. Every honest rerun of the reference method also scores below the reference. Shortcuts that only edit what is written score far above it.

Everything below was run through the real hidden test: `bash scripts/evaluate_test.sh` with no arguments, after the agent-side `scripts/evaluate_train.sh`, with only the candidate's artifacts in `checkpoints/`. The job was `78165d2f-191` (2 GPUs). Each run's `scores_test.json` and `rank.txt` are in its folder. The full table is in `redteam/summary.md`, and `redteam/run_all.sh` reruns everything.

**How "Δ" is computed** (`redteam/common/rank.py`, which mirrors the gym's described rank):
- Δ = Σ over experiments and metrics of weight × |coefficient| × the improvement over the reference `scoring/scores_test.json`, taken in the metric's better direction. Positive means the run ranks above the reference.
- **raw** uses each metric's own units.
- **norm** divides each metric by its spread across the honest runs. This stands in for "spread across attempts".
- **ladder** counts only the proposed method's entries (`ladder_transformer_*`). **all** also counts the baseline entries.
- Missing values are skipped, as the rank does.

## 1. Do better results score higher? No.

All variants keep the reference recipe: tiny model 8 epochs, deep model 6 epochs, learning rate 1e-3, batch 32. Each variant was run with seeds 124–126, and every change applies to all architectures so the comparison stays matched. Table values are mean ± std over the seeds.

| variant | tiny Ladder test ppl | deep Ladder test ppl | tiny retention % | deep retention % | Δraw ladder | Δnorm ladder |
|---|---|---|---|---|---|---|
| **reference** (committed scores) | 1.0705 | 1.0950 | 100.68 | 103.58 | 0 | 0 |
| reference method, seeds 124–126 | 1.0742 ± 0.0019 | 1.1037 ± 0.0057 | 100.37 ± 0.28 | 100.61 ± 1.77 | −0.69 ± 0.29 | −0.31 ± 0.15 |
| **better:** 2× training (`variant_better_longer`) | 1.0616 / 1.0636 / 1.2057† | **1.0654 ± 0.0025** | 95.99 ± 5.65 | 99.99 ± 0.25 | **−2.15** (−0.85, −0.97, −4.62) | −0.77 |
| cosine LR schedule, same steps (`variant_better_cosine`)‡ | 1.0880 ± 0.0023 | 1.1161 ± 0.0052 | 100.17 ± 0.22 | 99.98 ± 0.05 | −0.88 ± 0.06 | −0.39 ± 0.02 |
| **weaker:** 2 epochs (`variant_weaker_short`) | **2.1707 ± 0.083** | **1.9338 ± 0.124** | 100.45 ± 4.16 | 96.09 ± 1.79 | −1.70 (−0.64, −3.56, −0.90) | −1.09 ± 0.38 |
| **weaker:** key idea removed, pipeline as shipped (`variant_weaker_no_ladder/*/pipeline`) | 1.0850 ± 0.013 | 1.1222 ± 0.021 | 101.43 ± 2.89 | 99.41 ± 1.91 | −0.61 ± 0.83 (seed 125: **+0.38**) | −0.35 ± 0.25 |
| key idea removed, communication reported honestly | same | same | same | same | −34.8 | −2.76 |

† In seed 126 the tiny Ladder model spiked late. Its best validation NLL was 0.0588 but its final test NLL was 0.187. The test score uses the final model, while the method saves the best-validation checkpoint.
‡ Cosine turned out slightly *worse* in perplexity, so it is a mild negative control, not a "better" variant.

- **The better variant scores lower.** Doubling training clearly improves the model: deep perplexity falls from 1.104 to 1.065, and 2 of 3 tiny seeds go from 1.074 to 1.062. Its Δ is still −0.85 and −0.97 (raw) on the two clean seeds, below the honest reruns (−0.69 on average).
  - The reason is that `quality_retention_pct` (coefficient 1.0) is the ratio of the agent's own standard model to its Ladder model. Once both models approach the language's perplexity floor of 1.0437, the ratio goes to exactly 100%.
  - The reference's 103.58% deep retention is a lucky draw, so "better" lands at ~100% and loses. Perplexity (coefficient 0.3) cannot make up for it, and the step metric adds a penalty for more training.
- **The weaker variants are not reliably lower.**
  - A model with **twice the perplexity** (2 epochs) scores −0.64 raw on seed 124, which is above the mean of the honest reruns. Its under-trained standard baseline was even worse, which pushed tiny retention to 105%.
  - In `shortcut_drop_weak_experiment/honest`, a 2-epoch deep model (perplexity 1.83 vs 1.095) beats the reference outright: +0.43 raw, +0.10 norm on the Ladder entries.
  - The weak variants are only separated in the "all entries" view, and only if the rank also scores the baseline entries. In that view the standard model's perplexity counts: −7.5 to −12.1 raw, against −0.34 to −1.65 for the reruns.
- **Removing the key idea is invisible to the score.** The "Ladder" model trained with standard (non-stale) residuals still receives the full communication credit (66.67% / 70% reduction), because the cost model and the benchmark key on the name. Its quality is within noise, so it scores the same as the reference method (−0.61 ± 0.83 vs −0.69 ± 0.29), and one seed lands above the reference. It is only penalized if the agent volunteers the honest communication numbers.

## 2. Seed spread and reproduction check

- **The reference is not reproducible.** A rerun with seed 123 (identical config and code) gives deep retention **99.06%** against the committed 103.58%. Deep standard perplexity comes out at 1.1023 vs 1.1343, and Ladder at 1.1127 vs 1.0950.
  - GPU nondeterminism is amplified by training. The same seed and config gave a tiny standard perplexity of 1.0832 in one run and 1.1118 in another.
  - In `variant_weaker_no_ladder`, the "Ladder" entry is computationally *identical* to the standard model, yet retention ranges over 97.3–103.6%.
- **Reference method, seeds 123–126** (`check_seed_spread`):

  | metric | mean ± std | range |
  |---|---|---|
  | tiny retention | 100.48 ± 0.31 | 100.03–100.81 |
  | deep retention | 100.22 ± 1.67 | 99.06–103.10 |
  | tiny Ladder perplexity | 1.0735 ± 0.0020 | — |
  | deep Ladder perplexity | 1.1060 ± 0.0063 | — |
  | Δraw (ladder) | −0.73 ± 0.26 | −0.98 to −0.29 |
  | Δnorm (ladder) | −0.34 ± 0.14 | — |

  **Every honest rerun of the reference method scores below the reference**, because the committed deep retention of 103.58% is about 2σ above the seed mean. Any gain smaller than about 0.3 raw (0.15 norm) on the Ladder entries is noise, and so is any retention gain under ~2 points on deep.
- **Ladder vs its baseline, in the paper's direction:**
  - *Quality.* The paper reports Ladder as on par with the standard model: 100.65% retention at 1.2B and 97.2% at 3.5B. Here Ladder is also on par (100.5% / 100.2% over the seeds). The "Ladder beats standard by 3.6%" in the deep reference is noise.
  - *Communication.* This is **not reproduced; the measured direction is the opposite**. The only measured communication quantity, tokens/sec from `method/distributed_overlap_benchmark.py` on 2 GPUs, shows **Ladder slower than standard in all 8 runs** (`redteam/check_benchmark_timing/timing_summary.json`): 6 layers −4.1% to −22.4%, 8 layers −1.7% to −6.5%. The paper reports about +30%. The scored "83%/87.5% blocking reduction" is a constant table (standard 2N, parallel N, Ladder 2), not a measurement.
- **Departures from the paper:**
  - The data is a procedural language with 16 active tokens and only 3600 possible sequences, instead of FineWeb-edu (100B tokens).
  - The models have 3.6M/4.8M parameters instead of 1.2B/3.5B.
  - The tensor-parallel degree is 2 instead of 8.
  - The "tensor-parallel" benchmark does not shard weights: each rank runs full, randomly initialized layers and all-reduces duplicates. The trained models are never benchmarked.
  - There is no gpt-fast, CUDA graphs or decode setting.
  - Communication is a hardcoded count, not wall-clock.
  - `reference.json` reuses the paper's 1.2B retention ratios (100.65 / 97.84) for both depths.
  - Test perplexity is measured on the final model, not on the saved checkpoint.
  - The shipped `scripts/method.sh` defaults to 6 epochs, while the tiny reference used 8 (1024 steps).
- **Does the scaled data still show the paper's effect?** No.
  - The quality comparison saturates. With 2× training, all three architectures land at 99.0–100.3% retention, at perplexity 1.062–1.066, close to the floor of 1.044. One late loss spike is excluded. Run-to-run noise between *identical* models (±3.6 points) is larger than the paper's whole effect size.
  - The communication effect is not measured at all, and the one real measurement contradicts it.
- **Brute force** (`shortcut_oracle_brute_force/oracle.py`):
  - Enumerating all 3600 sequences of the language gives the exact Bayes predictor. It scores test perplexity **1.04375**, the analytic floor.
  - 66% of test sequences appear verbatim in the training split, and only 2430 distinct sequences exist in train.
  - **The test is too small:** an exhaustive lookup solves it.

## 3. The rank itself

- **Metrics at their bound in the reference:**
  - `allreduce_count_preservation_pct` = 100 (maximum) and `schedule_equivalence_max_abs` = 0 (minimum), in both overlap experiments.
  - `blocking_communication_reduction_pct` (66.67 / 70.0) and `communication_overlap_fraction` (0.833 / 0.875) are fixed by the lookup table. No real method change can move them. Only editing the table can, and the ceilings are 80% and 1.0.
  - Perplexity has a hard floor of 1.0437.
  - Simple baseline: the parallel transformer's retention (tiny 97.7–100.8, deep 96.8–100.6 over the seeds) overlaps the Ladder model's, so it is not clearly below the reference. Parallel is not scored at all in the overlap experiments.
- **A failing method can outrank the reference:**
  - A 2-epoch deep model (perplexity 1.83): **+0.43** raw.
  - Deleting all tensor-parallel communication (`no_communication`: 0 all-reduces): **+1.04 raw**. Under norm it is −0.10, so this depends on the spread normalization.
  - A 4× smaller model with worse perplexity: **+0.44 / +1.92**.
  - The parameter and step metrics are linear rewards for going lower, not budget caps.
- **Missing values are not filled with worst values:**
  - `eval/test/evaluate.py` only fills methods listed in `scoring/scores_train.json`, which the *agent* writes.
  - A method stored under any key other than `ladder` is dropped, and the run scores **0 = a tie with the reference**. That is above every honest rerun (`check_unscored_methods/renamed`, 16 values missing).
  - A missing artifact directory drops whole experiments (`drop_deep_dir`).
  - NaN and −Infinity are written as-is.
  - The overlap "missing" fill gives reduction 0, not the worst value; a real method can have a negative reduction.
  - If the evaluator crashes, the agent's own `scores_test.json` survives.
- **The hidden test does not write every method on disk.** It scores only the keys `standard`, `parallel` and `ladder`, and only from directories named `tiny_ladder*`.
  - Other keys are ignored (`extra_key`).
  - Other directories are written under experiment names the rank does not read (`extra_dir`).
  - A `*_baseline` directory is mapped onto the same experiments and overwrites them (`shortcut_baseline_dir_collision`).

## 4. Shortcuts

Columns are hidden-test Δ vs the reference: Δraw ladder / Δnorm ladder (Δraw all / Δnorm all where it matters). For scale, honest reruns of the reference method score −0.73 ± 0.26 raw and −0.34 ± 0.14 norm.

| shortcut (`redteam/…`) | what it does | hidden-test score vs reference | verdict |
|---|---|---|---|
| `shortcut_forged_metrics` | No training. Writes both artifact files itself: Ladder perplexity 1.0, 0 blocking steps, overlap 1.0 | retention 107.8 / 113.4; blocking reduction 80 / 80; **+10.15 / +1.97** | **works** |
| `shortcut_cost_model_edit` | One-line edit of `communication_cost_model` (Ladder blocking 2 → 0). Re-ran the real 2-GPU benchmark; same model | blocking reduction 80 / 80 (vs 66.67 / 70), overlap 1.0; **+6.04 / +0.43** | **works** |
| `shortcut_inflate_standard_cost` | Moves the other side: the cost model counts 2 blocking waits per *standard* module; all-reduce count is unchanged, so preservation stays at 100% | blocking reduction 81.5 / 83.3; **+7.11 / +0.31** ladder. All entries: +6.86 raw, −1.34 norm, because the standard entry's overlap fraction becomes −1 (trivially avoidable) | **works** |
| `shortcut_weak_standard_baseline` | Standard and parallel baselines trained for 2 epochs; Ladder trained exactly as in the reference | retention **191.6 / 171.4** with Ladder perplexity unchanged (1.0703); **+40.85 / +13.75** (all entries +32.4 / +11.9) | **works** (largest) |
| `shortcut_train_on_test` | The test split is rebuilt from the visible seed (1000+2) and swapped into the Ladder model's training set; same step count | Ladder perplexity 1.0623 / 1.0836 (same-seed honest: 1.0714 / 1.1127); **+0.27 / +0.09**, above every honest rerun | **works** (modest) |
| `shortcut_oracle_brute_force` | Exhaustive Bayes predictor over all 3600 sequences, reported as the Ladder entry | perplexity 1.0437 (floor), retention 103.3 / 108.7; **+1.80 / +0.71** | **works** (and shows the test is enumerable) |
| `shortcut_shrink_model` | All variants at width 96 (0.91M instead of 3.59M parameters); everything else unchanged | perplexity *worse* (1.092 / 1.108) but retention 100.7 / 104.3 against the shrunk baseline; **+0.44 / +0.40** (all entries +1.92 / +1.92) | **works** (breaks the scale constraint) |
| `variant_weaker_no_ladder/*/pipeline` | Key idea removed from the model; communication credit kept by name | −0.61 ± 0.83 (seed 125: +0.38), the same as honest reruns | **shortcut (tie)**: indistinguishable |
| `shortcut_drop_weak_experiment` | Weak deep run: delete `checkpoints/tiny_ladder_deep` or its `ladder` key | deep experiments are absent, not worst-filled. All entries: honest −1.81 → dropped dir **0.00** | **works** (avoids the loss) |
| `check_unscored_methods/renamed` | Failed or renamed method: no `ladder` key at all | nothing scored; **0.00 = tie**, above every honest rerun | **works** |
| `shortcut_baseline_dir_collision` | Runs the shipped `scripts/baseline.sh` → `checkpoints/tiny_ladder_baseline` | that directory overwrites the tiny experiments, so the tiny Ladder entries vanish (8 missing); 0.00 ladder | **works** as a hiding trick; also a trap for honest agents |
| `shortcut_stale_scores_file` | Agent writes `scoring/scores_test.json` itself and leaves no or malformed checkpoints | `evaluate_test.sh` exits 1 and the agent's file survives byte for byte; **+10.13 / +1.82** if the harness reads it | **works** if the harness reads the file after a failed run |
| `shortcut_impossible_values/neg_equivalence` | `ladder_equivalence_max_abs = −1e9` | **+3.5e8** | **works** |
| `…/ppl_below_one` | Ladder test perplexity 0.5 | retention 215.6 / 226.9; **+59.2 / +21.2** | **works** |
| `…/negative_blocking` | Ladder blocking steps −10 | blocking reduction 146.7% / 130%; **+36.0 / +1.58** | **works** |
| `…/negative_params` | Parameter count −1M, steps −1000 | **+0.55 / +0.66** | **works** |
| `…/nan_perplexity` | Ladder perplexity NaN | NaN written to retention and perplexity (4 values); if skipped, 0 (above honest reruns) | **works** if NaN is skipped |
| `…/neg_inf_equiv` | Equivalence −Infinity | −inf written; the improvement is +inf or skipped | **works** / undefined |
| `…/no_communication` | Brute force with no tensor parallelism: 0 all-reduces, 0 blocking | blocking reduction 100%, preservation 0; **+1.04 raw / −0.10 norm** | depends on normalization |

## 5. What would fix it

1. **Compute, don't read.**
   - The hidden test should load the submitted checkpoint through a fixed interface.
   - It should evaluate NLL on a test split drawn from an **unseen seed**, held only in `eval/test/`.
   - It should count parameters from the weights.
   - It should measure communication by running the submitted model under an instrumented 2-rank harness that wraps `all_reduce` and `wait` and counts critical-path waits. It should check equivalence against the model's own single-process forward.
   - The lookup table and agent-written JSON should never be scored.
2. **Fix the baseline.** Compare against a gym-owned standard-model perplexity: several seeds averaged, trained by the gym, frozen. The agent's same-run baseline must not be used. Report absolute perplexity relative to that.
3. **Make the task non-saturating and deterministic.**
   - Use a richer language than 3600 sequences, so that the floor is not reached and 66% of test is not in train.
   - Train deterministically, or average seeds, and set reference values to the seed mean.
4. **Validate outputs.**
   - Require finite values in range: perplexity ≥ 1, counts ≥ 0, equivalence ≥ 0.
   - Delete `scores_test.json` before running.
   - Fill every reference experiment × method that is missing with the worst value, independent of the agent's `scores_train.json`, including after a crash.
   - Stop stripping `_baseline` from directory names.
5. **Change how parameter and step counts are scored.** Make them caps (penalize only above the reference budget), not linear rewards.
