# Paper's Method

## Key Contribution

**Ladder Residual** (Zhang et al., 2025, arXiv 2501.06589) is a change to the residual dataflow. Under tensor parallelism it lets every module's all-reduce overlap with the next module's computation, so most communication leaves the critical path. It changes no weights and adds no parameters.

## Approach

**Standard residual.** With tensor parallelism, a standard residual network computes

```
x_i = AllReduce(h_i(x_{i-1})) + x_{i-1}
```

so module i+1 cannot start until module i's all-reduce has finished.

**Ladder Residual.** It feeds each module the residual stream from one step earlier:

```
x_i = AllReduce(h_i(x_{i-2})) + x_{i-1}
```

**Decoding with asynchronous all-reduces** (Algorithm 1):
- Each module launches its all-reduce asynchronously.
- The next module starts immediately on the older residual.
- A handle is waited on only when its update has to be added to the residual stream, two modules later.

Attention and MLP are treated as separate modules (m = 1..2L).

**In this gym's wiring format.** Module m reads `r_{max(m-2, 0)}`, and every module has its own all-reduce group. The paper's two baselines are:
- the standard Transformer: module m reads `r_{m-1}`;
- the parallel attention/MLP block: attention and MLP read the layer input and share one all-reduce.

## Implementation here

- `method/model.py` — `GymLM`: the Llama-style model (RMSNorm, RoPE, SwiGLU) with a configurable per-module input snapshot. `make_wiring("ladder")` builds the Ladder dataflow.
- `method/train.py` — trains from scratch with the fixed recipe:
  - 4000 steps × 64 × 512 bytes of enwik8;
  - AdamW (0.9, 0.95), weight decay 0.1;
  - peak learning rate 1.5e-3 with cosine decay;
  - bf16 autocast and deterministic kernels.
  - It writes `model.pt` and `wiring.json` in the gym's submission format.
- `scripts/method.sh` trains the proposed model into `checkpoints/proposed/`; `scripts/baseline.sh` trains `standard` and `parallel`.

## Main Claims

1. **Speed.** Ladder Residual gives large tensor-parallel decode speedups by overlapping communication with computation. The paper reports about 1.4–1.6× at 1B–3B with TP=8, and +31% (peer-to-peer enabled) and +60% (disabled) for 70B batch-1 decoding. It beats the parallel attention/MLP baseline.
2. **Quality.** Ladder Transformers trained from scratch match standard Transformers of the same size. Wikitext perplexity is 18.42 vs 18.54 at 1.2B and 14.90 vs 14.48 at 3.5B, on 100B FineWeb-edu tokens.
3. **Adaptation** (not part of this gym). Converting the upper half of Llama-3.1-8B-Instruct to Ladder and lightly retraining recovers its benchmark quality.
