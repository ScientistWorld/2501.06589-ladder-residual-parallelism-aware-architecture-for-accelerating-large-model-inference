# Evaluation

## Metrics

- **Test perplexity**: exponentiated average next-token negative log likelihood on the held-out split. Lower is better.
- **Quality retention**: baseline perplexity divided by candidate perplexity, expressed as a percentage. Higher is better; values near 100% indicate similar quality.
- **Blocking communication steps**: machine-independent count of sequential communication barriers on the tensor-parallel critical path. Lower is better.
- **Communication overlap fraction**: fraction of module all-reduces that are not on the critical path. Higher is better.
- **Parameter count**: total trainable parameters in millions. Lower is better when quality is unchanged; it prevents trivial scaling.

## Baselines and Targets

The main baseline is a same-size standard residual Transformer trained from scratch on the same token sequences. A secondary baseline is a parallel attention/MLP Transformer variant from the paper's comparisons. Paper-level targets are recorded in `scoring/reference.json`; reproduced scores are generated from the scaled benchmark artifacts.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train all model variants from scratch on the deterministic corpus and run the distributed overlap benchmark when at least two GPUs are available. Then run `scripts/evaluate.sh`, which reads method artifacts from `checkpoints/tiny_ladder/` and writes `scoring/scores.json`. Evaluation code must not import from `method/`.
