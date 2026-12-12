# Progress

## Current state (hardening iteration, 2026-12-12)

The procedural-data gym described in the older notes below has been **replaced**. For the current gym see:
- `briefing/`, `scoring/` and `DESIGN_NOTES.md`;
- `HARDENING.md`, which covers before/after results, the shortcuts fixed and those left.

Current hidden-test results (job `0068b2c8-b58`):

| | retention small / large (%) | speedup (%) |
|---|---|---|
| Ladder (seed 0) | 97.00 / 100.50 | 61.5 / 63.7 |
| Ladder seeds 0–2 | 98.0 ± 0.7 / 100.2 ± 0.4 | |
| parallel | 97.72 / 98.86 | 30.7 |
| standard | 99.02 / 99.67 | 0 |

Training is deterministic, with no wall-clock limits. `scripts/run.sh` reproduces the reference end to end; with `RUN_HARDENING=1` it also reruns all hardening checks.

## History (previous gym, superseded)

## What Works

- Continuation audit on 2026-06-18 confirmed that the implementation is the actual Ladder Residual stale-input algorithm rather than a surrogate, and that evaluation reads artifacts without importing `method/`.
- Paper analysis and briefing are filled in.
- `method/ladder_transformer.py` implements standard residual, parallel attention/MLP, and Ladder residual variants.
- `method/distributed_overlap_benchmark.py` uses real `torch.distributed.all_reduce(async_op=True)` handles for the Ladder communication-overlap path.
- Fixed the async distributed Ladder benchmark schedule on 2026-06-18 so it matches the trained stale-input forward pass: before computing module k, it waits/adds module k-2, then launches the next async all-reduce.
- Added an async-vs-direct Ladder equivalence check to `method/distributed_overlap_benchmark.py`; future scored overlap artifacts include `schedule_equivalence_max_abs`.
- `eval/evaluate_ladder.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- `python validate.py --reference-only` passes after staging the new modules.
- Continuation audit found no completed job artifacts. The code is a real scaled implementation of Ladder Residual, but the previous evaluator emitted non-reference method keys; this has been fixed.
- Job `5384e6e1-80b` completed with exit code 0, producing expected artifacts under `checkpoints/tiny_ladder/`.
- `scores.json` is generated from artifacts and validates against the scaled benchmark reference.
- Job `15db70b8-a0d` completed with exit code 0 after the corpus fix and reproduced the scaled core claim.
- `python validate.py --compare` and `python validate.py --post-reproducer` both pass on the generated artifacts.
- Fixed `eval/evaluate_ladder.py` so `scripts/baseline.sh` can evaluate baseline-only artifacts instead of failing when no Ladder artifact is present.
- Fixed the default evaluator so missing distributed-overlap artifacts receive a large schedule-equivalence penalty instead of a free zero-error score.
- Added raw perplexity to quality scores and tightened target docs to name all communication-preservation and training-budget constraints.
- Job `ed6f7cd4-5d3` completed with exit code 0, repeating the overlap and quality-retention experiments with an 8-layer model.
- The four-experiment score file validates and covers both the minimum scaled claim and the additional depth setting.

## Results

- Current milestone: `core_claim_plus`.
- Communication critical-path reduction matches the Ladder schedule in the scored 2-GPU benchmark: blocking steps drop from 12 to 2, an 83.33% reduction with 0.833 overlap fraction.
- Scaled from-scratch language modeling quality is retained in the 6-layer setting: standard procedural-corpus PPL 1.078, parallel PPL 1.073, Ladder PPL 1.071. Relative to the standard model, Ladder quality retention is 100.68%.
- The 8-layer setting broadens the claim: blocking steps drop from 16 to 2, an 87.50% reduction with 0.875 overlap fraction, and async-vs-direct Ladder equivalence remains 0.0 max absolute error.
- 8-layer quality is also retained: standard procedural-corpus PPL 1.134, parallel PPL 1.159, Ladder PPL 1.095. Relative to the standard model, Ladder quality retention is 103.58%, while the parallel baseline is 97.87%.
- `scores.json` uses quality-retention ratios rather than raw procedural-corpus perplexity, so the scored quality metric stays comparable to the paper's reported standard-normalized quality retention.
- The measured tiny wall-clock benchmark remains noisy and showed -10.73% token/sec improvement in the 6-layer run and -6.22% in the 8-layer run. These are retained in `scores.json` as context, but they are not the primary score because the gym uses hardware-independent communication-path metrics as required.

## Remaining

- Higher milestones would require broadening the reproduction to additional model scales, tensor-parallel degrees, P2P-disabled settings, adaptation experiments, or real language corpora.
- The paper's full H100 / 8-way tensor-parallel wall-clock results are not reproduced in this scaled gym.

## Issues

- Continuation audit found and fixed a baseline-script compatibility issue: `scripts/baseline.sh` generated only standard/parallel artifacts while the evaluator previously required Ladder results.
- The login node does not have PyTorch installed, so only syntax-level validation was possible locally. PyTorch is installed through `environment/setup.sh` for the scheduled job.
- Fixed a container/script mismatch where the CUDA base image installed `python3` but scripts invoked `python`.
- Fixed `eval/evaluate_ladder.py` to write method names and metrics known to `scoring/reference.json`, so `validate.py --compare` can run after artifacts are generated.
- Fixed the corpus generator after finding the original generator injected fresh random information at every timestep, making the task close to impossible for a causal LM.
- PyTorch reported a missing NumPy warning during the job, but the reproduction does not depend on NumPy and completed successfully.
- `README.md` and `manifest.json` appear as busy character devices in the working tree. They could not be repaired from the agent environment, so commits should avoid those paths.

## Deviations from Paper

- The paper trains 1.2B and 3.5B models on 100B FineWeb-edu tokens; this reproduction uses a much smaller Llama-like Transformer and deterministic procedural token data to fit the available budget.
- The paper benchmarks 8-way or larger tensor parallelism on H100 systems; this reproduction targets a 2-GPU scheduled benchmark with real async all-reduces and also reports a machine-independent critical-path communication metric because wall-clock speed is hardware dependent.
- The distributed benchmark reproduces Ladder Residual's async all-reduce ordering and stale-input computation, but it does not shard the Transformer matmuls across ranks the way a production tensor-parallel engine would.
- The scoring reference now focuses on scaled runnable experiments. Paper-reported values remain documented in the briefing, while `scores.json` measures artifacts that this workspace can reproduce within budget.
