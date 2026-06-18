# Research Direction

## Research Problem

This benchmark studies whether language-model systems can reduce blocking communication in tensor-parallel inference while maintaining same-scale language-model quality.

## Core Contribution Scope

Work must remain within communication-aware autoregressive language modeling. Improvements should change the model execution, distributed dataflow, or synchronization strategy so that distributed inference exposes less blocking communication without sacrificing quality.

## Approach Scope

Valid work may modify communication scheduling, synchronization placement, module ordering, training or adaptation recipes, or closely related communication-overlap variants. The central object of study must remain a same-scale autoregressive language model evaluated for both communication exposure and quality retention.

## Out of Bounds

- Replacing the task with a non-language-model benchmark.
- Beating quality by using a larger model, pretrained checkpoint, or external corpus while leaving communication behavior unchanged.
- Reporting only single-process simulated communication for the primary overlap score.
- Switching to an unrelated task or architecture family whose gains do not test communication-aware language-model inference.
