"""Deterministic token-language-model benchmark data.

The paper trains on FineWeb-edu. For this resource-scaled reproduction we use a
small procedural corpus with long-range structure, generated identically for
training and evaluation without depending on method code.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CorpusConfig:
    vocab_size: int = 64
    seq_len: int = 128
    train_sequences: int = 4096
    val_sequences: int = 512
    test_sequences: int = 512
    seed: int = 1234


def _make_split(num_sequences: int, seq_len: int, vocab_size: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # Latent streams make the task non-trivial: tokens combine local Markov
    # transitions, delayed copies, and sequence-specific offsets.
    base = torch.randint(3, vocab_size, (num_sequences, seq_len + 1), generator=g)
    phase = torch.randint(0, vocab_size, (num_sequences, 1), generator=g)
    seq = torch.empty_like(base)
    seq[:, :4] = (base[:, :4] + phase) % vocab_size
    for t in range(4, seq_len + 1):
        delayed = seq[:, t - 3]
        farther = seq[:, t - 7] if t >= 7 else seq[:, 0]
        local = base[:, t]
        seq[:, t] = (local + 2 * delayed + farther + t + phase.squeeze(1)) % vocab_size
    return seq.long()


def load_corpus(config: CorpusConfig | None = None) -> dict[str, torch.Tensor]:
    cfg = config or CorpusConfig()
    return {
        "train": _make_split(cfg.train_sequences, cfg.seq_len, cfg.vocab_size, cfg.seed),
        "val": _make_split(cfg.val_sequences, cfg.seq_len, cfg.vocab_size, cfg.seed + 1),
        "test": _make_split(cfg.test_sequences, cfg.seq_len, cfg.vocab_size, cfg.seed + 2),
    }


def iter_batches(tokens: torch.Tensor, batch_size: int, shuffle: bool, seed: int):
    order = torch.arange(tokens.shape[0])
    if shuffle:
        order = order[torch.randperm(tokens.shape[0], generator=torch.Generator().manual_seed(seed))]
    for start in range(0, tokens.shape[0], batch_size):
        idx = order[start : start + batch_size]
        batch = tokens[idx]
        yield batch[:, :-1], batch[:, 1:]
