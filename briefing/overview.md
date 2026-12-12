# Overview

- **Paper ID:** 2501.06589
- **Title:** Ladder-Residual: Parallelism-Aware Architecture for Accelerating Large Model Inference with Communication Overlapping
- **Domain:** Language models / distributed inference
- **TL;DR:** Ladder Residual feeds each Transformer module a residual stream that is one step stale. Each tensor-parallel all-reduce can then overlap with the next module's computation, giving large decode speedups at comparable quality.

## Short Summary

The paper targets the communication bottleneck of tensor-parallel LLM inference. It feeds each module a stale residual input while keeping the normal residual accumulation, so asynchronous all-reduces overlap with subsequent compute. It reports:
- large inference speedups across Llama-like sizes;
- from-scratch 1.2B and 3.5B Ladder Transformers with quality close to standard Transformers;
- an upper-layer adaptation of Llama-3.1-8B-Instruct.

## This Gym (scaled reproduction)

- Byte-level language modelling. Training uses enwik8; the hidden test uses unseen Wikipedia text.
- Two fixed shapes, 6.6M and 21.4M parameters, standing in for the paper's 1.2B and 3.5B. All trained from scratch on the same about 131M bytes.
- **Quality** is the evaluator's own held-out perplexity relative to a frozen standard Transformer of the same shape.
- **Speed** is a deterministic two-stream (compute and communication) schedule of the submitted dataflow.

## Key Results

| model | small retention % | large retention % | simulated speedup % (small / large) |
|---|---|---|---|
| Ladder | 97.0 | 100.5 | 61.5 / 63.7 |
| parallel attention/MLP | 97.7 | 98.9 | 30.7 / 30.7 |
| standard | 99.0 | 99.7 | 0 / 0 |

These are hidden-test results. Ladder is seed 0; over seeds 0–2 its retention is 98.0 ± 0.7 (small) and 100.2 ± 0.4 (large).

Paper, for comparison:

| model | retention, 1.2B / 3.5B | speedup |
|---|---|---|
| Ladder | 100.7 / 97.2 | 1.4–1.6× at 1B–3B |
| parallel | 97.8 / 96.8 | about 31% (70B) |
