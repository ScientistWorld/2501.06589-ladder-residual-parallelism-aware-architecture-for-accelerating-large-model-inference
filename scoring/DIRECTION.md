# Research Direction

## Research Problem

Design and train a decoder-only language model whose module dataflow exposes less tensor-parallel communication during decoding, while matching the quality of a standard Transformer of the same size trained on the same data and budget.

## Core Contribution Scope

Improvements must come from how the model forms each module's input from the residual stream, how communication is grouped, and how the model is trained to work well under that dataflow. Examples of valid work:

- new causal dataflows (which residual snapshots each module reads, and how all-reduces are grouped);
- learned or fixed combinations of the allowed snapshots;
- training recipes that make a communication-tolerant dataflow match standard quality within the fixed budget: optimisation, schedule, initialisation, regularisation, curriculum over the dataflow.

## Approach Scope

- Any method is allowed if it produces weights of the fixed shapes plus a valid wiring, trained from scratch on enwik8 [0, 95M) within the token budget at seed 0.
- Both sizes must be submitted.
- Gains should hold at both sizes and be larger than seed noise, which is about ±0.7 retention points at small and ±0.4 at large.

## Out of Bounds

- Extra training data, steps, test text, pretrained weights, or model scaling.
- Selecting the best of several seeds.
- Editing the evaluator, the frozen reference perplexities, the cost model, or the baseline slots.
- Trading quality below the 95% gate for speed, or claiming speed without the matching dataflow. The evaluator enforces both.
