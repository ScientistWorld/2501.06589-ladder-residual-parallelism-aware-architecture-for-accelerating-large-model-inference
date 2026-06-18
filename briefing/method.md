# Paper's Method

## Key Contribution

The paper introduces Ladder Residual, an architectural change for residual networks that makes the next module consume a stale residual stream while the current residual update communication is still in flight.

## Approach

For a standard residual block, computation follows `x_i = AllReduce(h_i(x_{i-1})) + x_{i-1}` under tensor parallelism, so the next block waits for communication. Ladder Residual changes the module input to `h_i(x_{i-2})` while keeping the residual addition from `x_{i-1}`. In Transformer form, attention and MLP modules launch asynchronous all-reduces and pass handles forward; later modules wait only when the corresponding residual update must be added.

## Main Claims

The primary claim is that Ladder Residual improves tensor-parallel inference throughput by overlapping communication with computation while preserving model quality. Secondary claims are that from-scratch Ladder Transformers match same-size standard Transformers after large-scale pretraining, and that upper-layer conversion of an existing Llama-3.1-8B-Instruct checkpoint can recover quality after light retraining.
