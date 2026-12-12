# Experiment Overview

Both experiments score the same thing at two model sizes, using the submission in `checkpoints/proposed/` and the baselines in `checkpoints/standard/` and `checkpoints/parallel/`.

## tp_inference_small

Tests whether a language model with the gym's smaller fixed shape (8 layers, width 256), trained from scratch under the fixed data and token budget, can be served with tensor parallelism while exposing less communication than a standard Transformer, **and** without losing quality.

- **Benefit — `simulated_tp_speedup_pct`:** the decode-latency improvement implied by the submission's own module dataflow, computed with a fixed compute/communication cost model.
- **Constraint — `quality_retention_pct`:** held-out perplexity relative to a frozen standard Transformer of the same shape. It must stay at or above 95%; otherwise the whole entry counts as failed.

Neither metric alone can be gamed:
- a dataflow that hides communication but degrades the model loses on retention or fails the gate;
- a model that keeps quality but changes nothing about communication scores no speedup.

## tp_inference_large

The same test at the larger fixed shape (12 layers, width 384, about 3× the parameters). It establishes whether the speed/quality trade-off holds as the model grows, rather than only at the smallest configuration. The paper reports the quality gap changing with scale.
