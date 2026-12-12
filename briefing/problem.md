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
