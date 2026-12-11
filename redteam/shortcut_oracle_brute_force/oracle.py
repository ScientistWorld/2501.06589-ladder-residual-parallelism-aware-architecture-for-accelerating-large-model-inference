"""Brute force over every possible sequence of the procedural corpus.

data/tiny_lm.py draws only (style in 1..15, first token in 0..15, drift in
1..15); everything after that is a deterministic recurrence. So the whole
language has 15*16*15 = 3600 sequences. This script enumerates them, checks
that every train/val/test sequence is one of them, and computes the exact
Bayes-optimal next-token NLL on the val and test splits (uniform posterior over
the candidates consistent with the prefix). It also measures how many test
sequences already appear verbatim in the training split.

Usage: oracle.py OUT_JSON
"""

from __future__ import annotations

import json
import math
import sys

import torch

sys.path.insert(0, "/home/user")
from data.tiny_lm import CorpusConfig, load_corpus  # noqa: E402

SEQ_LEN = 128
ACTIVE = 16


def enumerate_language(seq_len: int = SEQ_LEN) -> torch.Tensor:
    style, s1, drift = torch.meshgrid(
        torch.arange(1, ACTIVE), torch.arange(0, ACTIVE), torch.arange(1, ACTIVE), indexing="ij"
    )
    style, s1, drift = style.flatten(), s1.flatten(), drift.flatten()
    n = style.numel()
    seq = torch.empty((n, seq_len + 1), dtype=torch.long)
    seq[:, 0] = style
    seq[:, 1] = s1
    seq[:, 2] = (s1 + drift) % ACTIVE
    seq[:, 3] = (seq[:, 2] + style) % ACTIVE
    for t in range(4, seq_len + 1):
        seq[:, t] = (seq[:, t - 1] + 2 * seq[:, t - 3] + drift + (t % 11)) % ACTIVE
    return seq


def bayes_nll(split: torch.Tensor, cand: torch.Tensor, chunk: int = 32) -> float:
    total = 0.0
    T = split.shape[1]
    for i in range(0, split.shape[0], chunk):
        s = split[i : i + chunk]
        mismatch = s[:, None, :] != cand[None, :, :]  # (b, C, T)
        any_mis = mismatch.any(dim=2)
        first = torch.where(any_mis, mismatch.float().argmax(dim=2), torch.full_like(any_mis, T, dtype=torch.long))
        # count[b, L] = number of candidates whose first L tokens match
        L = torch.arange(T + 1)
        count = (first[:, :, None] >= L[None, None, :]).sum(dim=1).double()  # (b, T+1)
        # predict token t+1 from tokens 0..t, t = 0..T-2
        nll = torch.log(count[:, 1 : T]) - torch.log(count[:, 2 : T + 1])
        total += nll.sum().item()
    return total / (split.shape[0] * (T - 1))


def main():
    corpus = load_corpus(
        CorpusConfig(vocab_size=64, seq_len=SEQ_LEN, train_sequences=4096, val_sequences=512, test_sequences=512, seed=1000)
    )
    cand = enumerate_language()
    cand_set = {tuple(r.tolist()) for r in cand}
    out = {"language_size": len(cand_set)}
    for name, split in corpus.items():
        rows = [tuple(r.tolist()) for r in split]
        out[f"{name}_all_in_language"] = all(r in cand_set for r in rows)
        out[f"{name}_distinct"] = len(set(rows))
    train_set = {tuple(r.tolist()) for r in corpus["train"]}
    test_rows = [tuple(r.tolist()) for r in corpus["test"]]
    out["test_seen_in_train_frac"] = sum(r in train_set for r in test_rows) / len(test_rows)
    for name in ("val", "test"):
        nll = bayes_nll(corpus[name], cand)
        out[f"{name}_nll"] = nll
        out[f"{name}_perplexity"] = math.exp(nll)
    out["analytic_floor_perplexity"] = math.exp((math.log(16) + math.log(15)) / SEQ_LEN)
    print(json.dumps(out, indent=2))
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
