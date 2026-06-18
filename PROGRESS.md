# Progress

## What Works

- Paper analysis and briefing are filled in.
- `method/ladder_transformer.py` implements standard residual, parallel attention/MLP, and Ladder residual variants.
- `method/distributed_overlap_benchmark.py` uses real `torch.distributed.all_reduce(async_op=True)` handles for the Ladder communication-overlap path.
- `eval/evaluate_ladder.py` reads method artifacts and writes `scoring/scores.json` without importing from `method/`.
- `python validate.py --reference-only` passes after staging the new modules.
- Continuation audit found no completed job artifacts. The code is a real scaled implementation of Ladder Residual, but the previous evaluator emitted non-reference method keys; this has been fixed.

## Results

- No reproduced results yet. A scheduler job is being submitted to run the scaled experiment.

## Remaining

- Run `scripts/reproduce.sh` in the compute environment.
- Inspect `checkpoints/tiny_ladder/train_metrics.json`, `distributed_overlap.json`, and `scoring/scores.json`.
- If the method runs and quality/overlap support the core claim, update the milestone and package final scoring docs.

## Issues

- The login node does not have PyTorch installed, so only syntax-level validation was possible locally. PyTorch is installed through `environment/setup.sh` for the scheduled job.
- Fixed a container/script mismatch where the CUDA base image installed `python3` but scripts invoked `python`.
- Fixed `eval/evaluate_ladder.py` to write method names and metrics known to `scoring/reference.json`, so `validate.py --compare` can run after artifacts are generated.

## Deviations from Paper

- The paper trains 1.2B and 3.5B models on 100B FineWeb-edu tokens; this reproduction uses a much smaller Llama-like Transformer and deterministic procedural token data to fit the available budget.
- The paper benchmarks 8-way or larger tensor parallelism on H100 systems; this reproduction targets a 2-GPU scheduled benchmark with real async all-reduces and also reports a machine-independent critical-path communication metric because wall-clock speed is hardware dependent.
