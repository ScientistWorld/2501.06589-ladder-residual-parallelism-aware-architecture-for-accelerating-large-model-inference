from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.append("/home/user")
from method.ladder_transformer import ModelConfig, TransformerLayer, communication_cost_model


def _aar(x: torch.Tensor):
    work = dist.all_reduce(x, op=dist.ReduceOp.SUM, async_op=True)
    return x, work


def standard_step(layers, x):
    for layer in layers:
        attn = layer.attn(layer.attn_norm(x))
        dist.all_reduce(attn)
        x = x + attn
        mlp = layer.mlp(layer.mlp_norm(x))
        dist.all_reduce(mlp)
        x = x + mlp
    return x


def ladder_step(layers, x):
    current = x
    pending = []
    for layer in layers:
        if len(pending) >= 2:
            prev, work = pending.pop(0)
            work.wait()
            current = current + prev
        attn, attn_work = _aar(layer.attn(layer.attn_norm(current)))
        pending.append((attn, attn_work))

        if len(pending) >= 2:
            prev, work = pending.pop(0)
            work.wait()
            current = current + prev
        mlp, mlp_work = _aar(layer.mlp(layer.mlp_norm(current)))
        pending.append((mlp, mlp_work))
    for prev, work in pending:
        work.wait()
        current = current + prev
    return current


def ladder_step_direct(layers, x, allreduce_scale):
    """Direct Ladder schedule used to sanity-check the async implementation."""

    history = [x]
    current = x
    for layer in layers:
        stale = history[-2] if len(history) >= 2 else history[-1]
        current = current + allreduce_scale * layer.attn(layer.attn_norm(stale))
        history.append(current)
        stale = history[-2]
        current = current + allreduce_scale * layer.mlp(layer.mlp_norm(stale))
        history.append(current)
    return current


def run_variant(variant, layers, x, warmup, steps):
    fn = ladder_step if variant == "ladder" else standard_step
    for _ in range(warmup):
        y = fn(layers, x)
    torch.cuda.synchronize() if x.is_cuda else None
    start = time.perf_counter()
    for _ in range(steps):
        y = fn(layers, x)
    torch.cuda.synchronize() if x.is_cuda else None
    elapsed = time.perf_counter() - start
    tokens = x.shape[0] * x.shape[1] * steps
    return {"elapsed_sec": elapsed, "tokens_per_sec": tokens / elapsed, "checksum": float(y.float().mean().item())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="checkpoints/tiny_ladder")
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--check-equivalence", action="store_true")
    args = p.parse_args()

    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    torch.manual_seed(77)
    cfg = ModelConfig(vocab_size=64, seq_len=args.seq_len, dim=args.dim, n_layers=args.layers, n_heads=args.heads)
    layers = torch.nn.ModuleList([TransformerLayer(cfg) for _ in range(args.layers)]).to(device).eval()
    x = torch.randn(args.batch_size, args.seq_len, args.dim, device=device)
    equivalence = None
    if args.check_equivalence:
        with torch.no_grad():
            async_y = ladder_step(layers, x.clone())
            direct_y = ladder_step_direct(layers, x.clone(), float(dist.get_world_size()))
            equivalence = float((async_y - direct_y).abs().max().item())
        dist.barrier()
    results = {
        "standard": run_variant("standard", layers, x, args.warmup, args.steps),
        "ladder": run_variant("ladder", layers, x, args.warmup, args.steps),
    }
    for name in list(results):
        results[name].update(communication_cost_model(args.layers, name))
    if rank == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        with (Path(args.output_dir) / "distributed_overlap.json").open("w") as f:
            json.dump(
                {
                    "world_size": dist.get_world_size(),
                    "ladder_equivalence_max_abs": equivalence,
                    "results": results,
                },
                f,
                indent=2,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
