# Overview

- **Paper ID:** 2501.06589
- **Title:** Ladder-Residual: Parallelism-Aware Architecture for Accelerating Large Model Inference with Communication Overlapping
- **Domain:** Language Models / Distributed Inference
- **TL;DR:** Ladder Residual changes residual dataflow so tensor-parallel communication can overlap with following computation while maintaining Transformer quality.

## Short Summary

The paper targets communication bottlenecks in tensor-parallel large-language-model inference. Its proposed architecture feeds each Transformer module a stale residual input while keeping the normal residual accumulation, allowing asynchronous all-reduces to overlap with subsequent module compute. The paper reports large inference speedups across Llama-like model sizes and shows that from-scratch Ladder Transformers retain quality close to standard Transformers. It also demonstrates upper-layer adaptation of Llama-3.1-8B-Instruct with limited retraining.

## Key Results

- Reported 70B tensor-parallel batch-1 token/sec improvement is 30.79% with P2P enabled and 59.87% with P2P disabled.
- A 1.2B Ladder Transformer trained on 100B FineWeb-edu tokens reports 58.92 average accuracy and 18.42 Wikitext perplexity, close to the standard 1.2B baseline.
- A 16-layer upper-half Ladder adaptation of Llama-3.1-8B-Instruct recovers average benchmark quality after retraining while retaining reported inference speedup.
