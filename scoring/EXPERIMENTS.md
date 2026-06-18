# Experiment Overview

## scaled_tensor_parallel_overlap

Tests whether a submitted system reduces blocking communication in a distributed inference setting. The purpose is to evaluate the central efficiency claim under a scaled setup where the hardware-independent communication critical path can be measured consistently across machines, while preserving the communication work and matching the direct computation.

## scaled_pretraining_quality

Tests whether a submitted system preserves language-model quality relative to a same-size reference model trained on the same data with the same token budget. This experiment guards against improving communication behavior by damaging model quality, using a larger model, or using extra optimization steps.

## scaled_tensor_parallel_overlap_deep

Repeats the communication-exposure test at a larger layer depth. This establishes whether the communication-overlap behavior scales beyond the minimum runnable model while preserving the same communication work.

## scaled_pretraining_quality_deep

Repeats the quality-retention test at the larger model depth. This guards against a communication-efficient design that only trains well in the smallest configuration or only under a different training budget.
