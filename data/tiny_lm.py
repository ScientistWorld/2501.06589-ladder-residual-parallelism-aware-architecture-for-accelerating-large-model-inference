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
    # The first few tokens define a latent recurrence. Subsequent tokens are
    # deterministic functions of delayed context, so a causal LM can learn the
    # task but random/untrained models remain near vocab-size perplexity.
    active_vocab = min(16, vocab_size)
    style = torch.randint(1, active_vocab, (num_sequences,), generator=g)
    drift = torch.randint(1, active_vocab, (num_sequences,), generator=g)
    seq = torch.empty((num_sequences, seq_len + 1), dtype=torch.long)
    seq[:, 0] = style
    seq[:, 1] = torch.randint(0, active_vocab, (num_sequences,), generator=g)
    seq[:, 2] = (seq[:, 1] + drift) % active_vocab
    seq[:, 3] = (seq[:, 2] + style) % active_vocab
    for t in range(4, seq_len + 1):
        seq[:, t] = (seq[:, t - 1] + 2 * seq[:, t - 3] + drift + (t % 11)) % active_vocab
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
