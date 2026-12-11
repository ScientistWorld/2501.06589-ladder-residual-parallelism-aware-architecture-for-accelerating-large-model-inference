"""Red-team copy of method/train.py with switches for audit variants.

Defaults reproduce method/train.py exactly (same model code from method/, same
corpus seed 1000, same optimizer, same artifact format). Extra switches:

  --device               which GPU to train on (lets two queues share a 2-GPU job)
  --lr-schedule cosine   linear warmup + cosine decay (a genuine recipe fix,
                         applied to every variant so comparisons stay matched)
  --ladder-forward standard
                         "key idea removed": the entry called "ladder" is trained
                         with the standard (non-stale) residual forward. The
                         communication fields are still produced by the method's
                         cost model, which keys on the variant name, exactly as
                         the shipped pipeline does.
  --variant-epochs v=E   per-variant epoch override (used to under-train the
                         same-run standard baseline)
  --test-into-train-variants v ...
                         replace the last N train sequences with the (fully
                         reconstructible) test split for these variants only,
                         keeping the step count unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.optim import AdamW

sys.path.insert(0, "/home/user")
from data.tiny_lm import CorpusConfig, iter_batches, load_corpus  # noqa: E402
from method.ladder_transformer import ModelConfig, TinyTransformerLM, communication_cost_model  # noqa: E402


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
    forward_variant = variant
    if variant == "ladder" and args.ladder_forward != "ladder":
        forward_variant = args.ladder_forward
    model = TinyTransformerLM(cfg, forward_variant).to(device)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_tokens = corpus["train"]
    if variant in args.test_into_train_variants:
        n = corpus["test"].shape[0]
        train_tokens = torch.cat([train_tokens[:-n], corpus["test"]], dim=0)
    epochs = args.epochs
    for item in args.variant_epochs:
        name, value = item.split("=")
        if name == variant:
            epochs = int(value)
    steps_per_epoch = math.ceil(train_tokens.shape[0] / args.batch_size)
    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(args.warmup_frac * total_steps))

    def lr_at(step):
        if args.lr_schedule == "constant":
            return args.lr
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))

    best = {"val_nll": float("inf"), "step": 0}
    step = 0
    for epoch in range(epochs):
        model.train()
        for x, y in iter_batches(train_tokens, args.batch_size, shuffle=True, seed=args.seed + epoch):
            step += 1
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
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
                    if args.save_checkpoints:
                        ckpt = {
                            "model": model.state_dict(),
                            "config": cfg.to_dict(),
                            "variant": variant,
                            "args": vars(args),
                        }
                        torch.save(ckpt, Path(args.output_dir) / f"{variant}.pt")
    if best["val_nll"] == float("inf"):
        best = {"val_nll": evaluate(model, corpus["val"], args.batch_size, device)["nll"], "step": step}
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
    p.add_argument("--min-lr", type=float, default=0.0)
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
    p.add_argument("--device", default=None)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--ladder-forward", choices=["ladder", "standard"], default="ladder")
    p.add_argument("--variant-epochs", nargs="*", default=[])
    p.add_argument("--test-into-train-variants", nargs="*", default=[])
    p.add_argument("--save-checkpoints", type=int, default=1)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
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
        print(json.dumps({k: results[variant][k] for k in ("variant", "train_steps", "test_perplexity")}), flush=True)
    with (out / "train_metrics.json").open("w") as f:
        json.dump({"results": results, "device": str(device)}, f, indent=2)


if __name__ == "__main__":
    main()
