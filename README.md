# Ladder-residual: parallelism-aware architecture for accelerating large model inference with communication overlapping

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.06589"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.06589-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.06589](https://arxiv.org/abs/2501.06589) |
|:---|:---|
| **Domain** | Language Models / Distributed Inference |
| **TL;DR** | Ladder Residual changes residual dataflow so tensor-parallel communication can overlap with following computation while maintaining Transformer quality. |

## Summary

The paper targets communication bottlenecks in tensor-parallel large-language-model inference. Its proposed architecture feeds each Transformer module a stale residual input while keeping the normal residual accumulation, allowing asynchronous all-reduces to overlap with subsequent module compute. The paper reports large inference speedups across Llama-like model sizes and shows that from-scratch Ladder Transformers retain quality close to standard Transformers. It also demonstrates upper-layer adaptation of Llama-3.1-8B-Instruct with limited retraining.

## Problem

Can an autoregressive language-model system reduce tensor-parallel inference communication exposure while preserving language-model quality relative to a same-size reference model trained under the same data and optimization budget?

## The paper's method

The paper introduces Ladder Residual, an architectural change for residual networks that makes the next module consume a stale residual stream while the current residual update communication is still in flight.

## Key results of the paper

- Reported 70B tensor-parallel batch-1 token/sec improvement is 30.79% with P2P enabled and 59.87% with P2P disabled.
- A 1.2B Ladder Transformer trained on 100B FineWeb-edu tokens reports 58.92 average accuracy and 18.42 Wikitext perplexity, close to the standard 1.2B baseline.
- A 16-layer upper-half Ladder adaptation of Llama-3.1-8B-Instruct recovers average benchmark quality after retraining while retaining reported inference speedup.

## Run it

```bash
pip install sciworld
sw research 2501.06589 --mode innovate --agent claude-code
sw evaluate 2501.06589
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

