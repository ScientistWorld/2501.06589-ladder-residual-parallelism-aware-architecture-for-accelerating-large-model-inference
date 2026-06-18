# Research Direction

## Research Problem

This benchmark studies whether residual language-model architectures can reduce blocking communication in tensor-parallel inference while maintaining same-scale language-model quality.

## Core Contribution Scope

Work must remain within communication-aware residual dataflow for Transformer-like language models. Improvements should change how residual streams, module inputs, or communication synchronization are arranged so that distributed inference exposes less blocking communication without sacrificing quality.

## Approach Scope

Valid work may modify stale-input schedules, residual routing, synchronization placement, module ordering, adaptation/training recipes for such architectures, or closely related communication-overlap variants. The central object of study must remain a residual Transformer-style language model evaluated for both communication exposure and quality retention.

## Out of Bounds

- Replacing the task with a non-language-model benchmark.
- Beating quality by using a larger model, pretrained checkpoint, or external corpus while leaving communication behavior unchanged.
- Reporting only single-process simulated communication for the primary overlap score.
- Switching to an unrelated architecture family whose gains do not test residual communication-overlap design.
