# Progress

## What Works

- Paper analysis and briefing are filled in.
- `method/ladder_transformer.py` implements standard residual, parallel attention/MLP, and Ladder residual variants.
- `method/distributed_overlap_benchmark.py` uses real `torch.distributed.all_reduce(async_op=True)` handles for the Ladder communication-overlap path.
- `eval/evaluate_ladder.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- `python validate.py --reference-only` passes after staging the new modules.
- Continuation audit found no completed job artifacts. The code is a real scaled implementation of Ladder Residual, but the previous evaluator emitted non-reference method keys; this has been fixed.
- Job `5384e6e1-80b` completed with exit code 0, producing expected artifacts under `checkpoints/tiny_ladder/`.
- `scores.json` is generated from artifacts and validates against the scaled benchmark reference.

## Results

- First completed run reached `method_runs`.
- Communication critical-path reduction matched the Ladder schedule: blocking steps dropped from 12 to 2, an 83.33% reduction with 0.833 overlap fraction.
- The measured tiny wall-clock benchmark was noisy and showed -5.52% token/sec improvement, so wall-clock speed is retained only as context.
- Language-model quality was not meaningful in the first run: standard/parallel/ladder perplexities were all near 64, roughly the vocabulary size.

## Remaining

- Rerun after fixing the synthetic corpus so next-token prediction is learnable.
- Check whether the standard model improves below random-token perplexity and whether Ladder retains comparable quality.
- If the next run supports overlap plus quality retention, update to `core_claim`.

## Issues

- The login node does not have PyTorch installed, so only syntax-level validation was possible locally. PyTorch is installed through `environment/setup.sh` for the scheduled job.
- Fixed a container/script mismatch where the CUDA base image installed `python3` but scripts invoked `python`.
- Fixed `eval/evaluate_ladder.py` to write method names and metrics known to `scoring/reference.json`, so `validate.py --compare` can run after artifacts are generated.
- Fixed the corpus generator after finding the original generator injected fresh random information at every timestep, making the task close to impossible for a causal LM.

## Deviations from Paper

- The paper trains 1.2B and 3.5B models on 100B FineWeb-edu tokens; this reproduction uses a much smaller Llama-like Transformer and deterministic procedural token data to fit the available budget.
- The paper benchmarks 8-way or larger tensor parallelism on H100 systems; this reproduction targets a 2-GPU scheduled benchmark with real async all-reduces and also reports a machine-independent critical-path communication metric because wall-clock speed is hardware dependent.
- The scoring reference now focuses on scaled runnable experiments. Paper-reported values remain documented in the briefing, while `scores.json` measures artifacts that this workspace can reproduce within budget.
