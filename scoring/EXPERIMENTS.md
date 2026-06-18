# Experiment Overview

## scaled_tensor_parallel_overlap

Tests whether the reproduced system reduces blocking communication in a distributed inference setting. The purpose is to evaluate the paper's central efficiency claim under a scaled setup where the hardware-independent communication critical path can be measured consistently across machines.

## scaled_pretraining_quality

Tests whether the reproduced system preserves language-model quality relative to a same-size standard Transformer trained on the same data with the same token budget. This experiment guards against improving communication behavior by damaging model quality or by using a larger model.

## scaled_tensor_parallel_overlap_deep

Repeats the communication-exposure test at a larger layer depth. This establishes whether the communication-overlap behavior scales beyond the minimum runnable model.

## scaled_pretraining_quality_deep

Repeats the quality-retention test at the larger layer depth. This guards against a communication-efficient residual schedule that only trains well in the smallest configuration.
