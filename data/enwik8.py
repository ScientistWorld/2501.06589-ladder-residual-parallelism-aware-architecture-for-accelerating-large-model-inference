"""enwik8 byte-level language-modelling data.

The paper pretrains on web text (FineWeb-edu) and reports Wikitext perplexity.
This scaled gym models raw UTF-8 bytes (vocabulary 256) of the first 10^8
bytes of an English Wikipedia dump (enwik8, fetched by scripts/download.sh):

* train      bytes [0, 95,000,000)
* validation bytes [95,000,000, 100,000,000); the visible evaluator scores the
  first 2 MiB of it.

The hidden test uses other held-out Wikipedia text that is not part of enwik8.
"""

from __future__ import annotations

from pathlib import Path

import torch

DATA_DIR = Path(__file__).resolve().parent / "downloads"
ENWIK8 = DATA_DIR / "enwik8"
TRAIN_END = 95_000_000
VAL_START = 95_000_000
VAL_END = 100_000_000
VAL_EVAL_BYTES = 2 * 1024 * 1024
VOCAB = 256
SEQ_LEN = 512


def load_split(split: str) -> torch.Tensor:
    """Return the requested split as a 1-D uint8 tensor."""
    if not ENWIK8.is_file():
        raise FileNotFoundError(f"{ENWIK8} not found; run scripts/download.sh")
    if split == "train":
        start, end = 0, TRAIN_END
    elif split == "val":
        start, end = VAL_START, VAL_END
    elif split == "val_eval":
        start, end = VAL_START, VAL_START + VAL_EVAL_BYTES
    else:
        raise ValueError(split)
    with ENWIK8.open("rb") as fh:
        fh.seek(start)
        raw = fh.read(end - start)
    if len(raw) != end - start:
        raise RuntimeError(f"{ENWIK8} is truncated; rerun scripts/download.sh")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def eval_windows(data: torch.Tensor, seq_len: int = SEQ_LEN) -> torch.Tensor:
    """Non-overlapping (seq_len + 1)-byte windows, as used by the evaluators."""
    n_win = data.numel() // (seq_len + 1)
    return data[: n_win * (seq_len + 1)].view(n_win, seq_len + 1).long()


def sample_batch(data: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator):
    """Random training windows; ``data`` may live on the GPU, offsets are drawn on the CPU."""
    offsets = torch.randint(0, data.numel() - seq_len - 1, (batch_size,), generator=generator)
    idx = offsets.to(data.device)[:, None] + torch.arange(seq_len + 1, device=data.device)[None, :]
    window = data[idx].long()
    return window[:, :-1], window[:, 1:]
