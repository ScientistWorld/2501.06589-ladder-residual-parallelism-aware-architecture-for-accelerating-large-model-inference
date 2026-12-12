# Evaluation

## Submission Format

A method is a directory `checkpoints/<method>/` containing one subdirectory per size (`small`, `large`), each with:

- **`model.pt`** — a plain `state_dict` of floating-point tensors, loaded with `torch.load(weights_only=True)`.
  - Keys and shapes must match the fixed architecture exactly:
    - `tok_embedding.weight`;
    - per layer `i`: `layers.{i}.attn_norm.weight`, `layers.{i}.attn.wqkv.weight`, `layers.{i}.attn.wo.weight`, `layers.{i}.mlp_norm.weight`, `layers.{i}.mlp.w13.weight`, `layers.{i}.mlp.w2.weight`;
    - `final_norm.weight`;
    - `lm_head.weight`;
    - optionally `input_mix`, of shape `[2L, 2L+1]`.
  - The shapes are listed in `param_shapes` in `eval/train/evaluate.py`.
  - The block is pre-norm RMSNorm (eps 1e-5), causal multi-head attention with RoPE (θ = 10000, half-split rotation), and a SwiGLU MLP. `w13` holds gate and up stacked, in that order.
- **`wiring.json`** — `{"input_source": [...], "allreduce_group": [...]}`, with one entry per module. Modules are numbered m = 1..2L: odd m is attention, even m is MLP.
  - `r_0` is the embedding output and `r_m = r_{m-1} + out_m`.
  - `input_source[m-1] = k` means module m's input is `r_k`.
  - `allreduce_group` is a contiguous, non-decreasing labelling starting at 0. Modules with the same label share one all-reduce, issued after the last of them.
  - A module may only read a snapshot whose all-reduce has completed before its own group starts. That means a group boundary `k` no later than the start of the module's group minus one.
  - If `input_mix` is present, module m's input is `Σ_k input_mix[m-1, k] · r_k`, and every non-zero weight must point at a snapshot that module m is allowed to read.

The evaluator runs its own forward pass. Nothing else in the directory is read; in particular, no number written by the method is trusted.

The slots `standard` and `parallel` are reserved for the two reference baselines and must use their canonical wirings. The proposed system goes in `checkpoints/proposed/`.

## Metrics (per size: experiments `tp_inference_small`, `tp_inference_large`)

- **`quality_retention_pct`** (higher is better) = `100 × PPL_ref / PPL`.
  - `PPL` is the submission's byte-level perplexity on held-out text, computed in fp32 under its own wiring.
  - `PPL_ref` is a frozen file in the evaluator directory: the mean over three seeds of a standard Transformer of the same shape, trained with the gym's reference recipe.
  - 100 means the same quality as that standard model.
- **`simulated_tp_speedup_pct`** (higher is better): the tensor-parallel decode-latency improvement over the standard dataflow of the same shape.
  - The submission's wiring is list-scheduled on one in-order compute stream and one in-order communication stream.
  - Module compute cost is proportional to the weights it reads per decode step: 4d² for attention, 3·d·ffn for the MLP.
  - Each all-reduce costs a fixed amount, chosen so that communication is 38% (fast interconnect) or 55% (no peer-to-peer) of standard-Transformer latency. The score is the mean of the two regimes.
  - It is deterministic and independent of hardware or load.

**Gate and failures.** An entry is scored with the worst value (0) in **both** metrics of that experiment if any of these hold:
- its quality retention is below 95%;
- files are missing;
- the wiring is invalid;
- tensors have the wrong keys or shapes, or are non-finite;
- the loss is non-finite.

`proposed` is always written. Each experiment has weight 0.5. Coefficients are 1.0 for retention and 0.5 for speedup (`scoring/reference.json`).

## Data

| split | source | size | used by |
|---|---|---|---|
| training | enwik8 bytes [0, 95,000,000) | 95M bytes | training |
| visible validation | enwik8 bytes from 95,000,000 | first 2 MiB used | `scripts/evaluate_train.sh`, `scripts/evaluate.sh` |
| hidden test | different Wikipedia text | 2 MiB | held by the hidden evaluator only |

`scripts/download.sh` fetches enwik8 and checks its sha256. Scoring windows are 513 bytes: 512 inputs plus targets, non-overlapping.

## Baselines and Reference Points

Both baselines are trained by `scripts/baseline.sh`:
- **standard** — a standard sequential Transformer of the same shape. It has 0 speedup by definition.
- **parallel** — the attention and MLP of each layer read the same input and share one all-reduce.

`scoring/reference.json` records the paper's numbers for these and the proposed system at its two from-scratch model sizes.

## Protocol

```bash
bash scripts/download.sh          # enwik8 (once, needs internet)
bash scripts/reproduce.sh         # trains proposed + baselines at both sizes, then scores
bash scripts/evaluate_train.sh    # visible scores -> scoring/scores_train.json
bash scripts/evaluate_test.sh     # hidden scores  -> scoring/scores_test.json (no arguments)
```

Each evaluator scores every method directory under `checkpoints/`.
