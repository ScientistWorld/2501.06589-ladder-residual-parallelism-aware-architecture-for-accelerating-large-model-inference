"""Train one model of the gym's architecture family from scratch and write a submission.

Output: ``<out>/<size>/model.pt`` (fp32 state_dict), ``<out>/<size>/wiring.json`` and
``<out>/<size>/train_log.json`` (diagnostics only; never read by the evaluators).

Recipe (paper Sec. 4.1.1, scaled): AdamW, BF16 mixed precision, cosine schedule
with linear warmup over the first 8% of tokens and decay to 10% of the peak
learning rate.  Scaled to this gym: byte-level enwik8, 512-byte context,
64 x 512 = 32,768 tokens per step, 4,000 steps (~131M tokens) for both sizes.
Training is deterministic for a given seed (fixed data order, deterministic
kernels), so a rerun reproduces the same checkpoint on the same hardware.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.enwik8 import SEQ_LEN, VOCAB, eval_windows, load_split, sample_batch  # noqa: E402
from method.model import SIZES, GymLM, make_wiring  # noqa: E402

DEFAULT_STEPS = 4000
DEFAULT_BATCH = 64
DEFAULT_LR = 1.5e-3


def lr_at(step: int, total: int, peak: float, warmup_frac: float = 0.08, final_frac: float = 0.1) -> float:
    warm = max(1, int(round(warmup_frac * total)))
    if step < warm:
        return peak * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return peak * (final_frac + (1.0 - final_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def val_nll(model: GymLM, device, batch: int = 32) -> float:
    """Byte NLL (nats) on the same 2 MiB validation slice the visible evaluator uses, fp32."""
    model.eval()
    windows = eval_windows(load_split("val_eval")).to(device)
    total, count = 0.0, 0
    for start in range(0, windows.shape[0], batch):
        w = windows[start : start + batch]
        logits = model(w[:, :-1])
        logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, w[:, 1:, None])
        total += float(-logp.double().sum())
        count += w[:, 1:].numel()
    model.train()
    return total / count


def train_one(args, size: str, device) -> None:
    out = Path(args.out) / size
    if (out / "model.pt").is_file() and (out / "train_log.json").is_file() and not args.force:
        print(f"[skip] {out} already trained")
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg = SIZES[size]
    if args.wiring_file:
        wiring = json.loads(Path(args.wiring_file.replace("{size}", size)).read_text())
    else:
        wiring = make_wiring(args.arch, cfg["n_layers"])

    torch.manual_seed(args.seed)
    model = GymLM(cfg, wiring, learn_mix=args.learn_mix).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and n != "input_mix"]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2 or n == "input_mix"]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    train = load_split("train").to(device)
    gen = torch.Generator().manual_seed(10_000 + args.seed)
    steps = args.steps
    t0 = time.time()
    losses = []
    for step in range(steps):
        lr = lr_at(step, steps, args.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = sample_batch(train, args.batch_size, SEQ_LEN, gen)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            lv = float(loss.item())
            losses.append([step, lv])
            if not math.isfinite(lv):
                print(f"[{out}] non-finite loss at step {step}", flush=True)
            print(f"[{out}] step {step:5d}/{steps} loss {lv:.4f} lr {lr:.2e} {time.time() - t0:7.1f}s", flush=True)
    train_time = time.time() - t0
    nll = val_nll(model, device)
    torch.save(model.submission_state(), out / "model.pt")
    (out / "wiring.json").write_text(json.dumps(wiring, indent=1) + "\n")
    log = {
        "size": size,
        "config": cfg,
        "arch": wiring.get("arch", "custom"),
        "seed": args.seed,
        "steps": steps,
        "batch_size": args.batch_size,
        "tokens": steps * args.batch_size * SEQ_LEN,
        "peak_lr": args.lr,
        "learn_mix": args.learn_mix,
        "parameters": sum(p.numel() for p in model.parameters()),
        "val_nll": nll,
        "val_bits_per_byte": nll / math.log(2.0),
        "train_seconds": train_time,
        "loss_curve": losses,
    }
    (out / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(f"[{out}] done: val bpb {log['val_bits_per_byte']:.4f} in {train_time:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="ladder", choices=["standard", "parallel", "ladder"])
    ap.add_argument("--wiring-file", default=None, help="custom wiring JSON; '{size}' is substituted")
    ap.add_argument("--learn-mix", action="store_true", help="learn input_mix weights over allowed snapshots")
    ap.add_argument("--sizes", nargs="+", default=["small", "large"], choices=list(SIZES))
    ap.add_argument("--out", required=True, help="submission directory, e.g. checkpoints/proposed")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    for size in args.sizes:
        train_one(args, size, device)


if __name__ == "__main__":
    main()
