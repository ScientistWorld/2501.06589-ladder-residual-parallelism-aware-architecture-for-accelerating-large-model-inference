from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch.optim import AdamW

sys.path.append("/home/user")
from data.tiny_lm import CorpusConfig, iter_batches, load_corpus
from method.ladder_transformer import ModelConfig, TinyTransformerLM, communication_cost_model


def evaluate(model, tokens, batch_size, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in iter_batches(tokens, batch_size=batch_size, shuffle=False, seed=0):
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    nll = total_loss / total_tokens
    return {"nll": nll, "perplexity": math.exp(min(20.0, nll))}


def train_variant(variant: str, args, corpus, device):
    torch.manual_seed(args.seed)
    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
    )
    model = TinyTransformerLM(cfg, variant).to(device)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_tokens = corpus["train"]
    best = {"val_nll": float("inf"), "step": 0}
    step = 0
    for epoch in range(args.epochs):
        model.train()
        for x, y in iter_batches(train_tokens, args.batch_size, shuffle=True, seed=args.seed + epoch):
            step += 1
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % args.eval_every == 0:
                metrics = evaluate(model, corpus["val"], args.batch_size, device)
                if metrics["nll"] < best["val_nll"]:
                    best = {"val_nll": metrics["nll"], "step": step}
                    ckpt = {
                        "model": model.state_dict(),
                        "config": cfg.to_dict(),
                        "variant": variant,
                        "args": vars(args),
                    }
                    torch.save(ckpt, Path(args.output_dir) / f"{variant}.pt")
    test = evaluate(model, corpus["test"], args.batch_size, device)
    comm = communication_cost_model(args.layers, variant)
    return {
        "variant": variant,
        "train_steps": step,
        "best_val_nll": best["val_nll"],
        "test_nll": test["nll"],
        "test_perplexity": test["perplexity"],
        "parameter_count": sum(p.numel() for p in model.parameters()),
        **comm,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["standard", "parallel", "ladder"])
    p.add_argument("--output-dir", default="checkpoints/tiny_ladder")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--vocab-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--train-sequences", type=int, default=4096)
    p.add_argument("--val-sequences", type=int, default=512)
    p.add_argument("--test-sequences", type=int, default=512)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus = load_corpus(
        CorpusConfig(
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            train_sequences=args.train_sequences,
            val_sequences=args.val_sequences,
            test_sequences=args.test_sequences,
            seed=1000,
        )
    )
    results = {}
    for variant in args.variants:
        results[variant] = train_variant(variant, args, corpus, device)
    with (out / "train_metrics.json").open("w") as f:
        json.dump({"results": results, "device": device}, f, indent=2)


if __name__ == "__main__":
    main()
