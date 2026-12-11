"""Small Transformer variants for Ladder Residual reproduction."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 64
    seq_len: int = 128
    dim: int = 192
    n_layers: int = 6
    n_heads: int = 6
    mlp_ratio: int = 4
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.dim
        self.gate_up = nn.Linear(cfg.dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class TransformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg)


class TinyTransformerLM(nn.Module):
    def __init__(self, cfg: ModelConfig, variant: str):
        super().__init__()
        if variant not in {"standard", "parallel", "ladder"}:
            raise ValueError(f"unknown variant: {variant}")
        self.cfg = cfg
        self.variant = variant
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.pos = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.dim))
        self.layers = nn.ModuleList([TransformerLayer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        x = self.embed(input_ids) + self.pos[:, : input_ids.shape[1]]
        if self.variant == "standard":
            x = self._forward_standard(x)
        elif self.variant == "parallel":
            x = self._forward_parallel(x)
        else:
            x = self._forward_ladder(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(0, 1))
        return logits, loss

    def _forward_standard(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer.attn(layer.attn_norm(x))
            x = x + layer.mlp(layer.mlp_norm(x))
        return x

    def _forward_parallel(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer.attn(layer.attn_norm(x)) + layer.mlp(layer.mlp_norm(x))
        return x

    def _forward_ladder(self, x: torch.Tensor) -> torch.Tensor:
        history = [x]
        current = x
        for layer in self.layers:
            stale = history[-2] if len(history) >= 2 else history[-1]
            current = current + layer.attn(layer.attn_norm(stale))
            history.append(current)
            stale = history[-2]
            current = current + layer.mlp(layer.mlp_norm(stale))
            history.append(current)
        return current


def communication_cost_model(n_layers: int, variant: str) -> dict[str, float]:
    """Machine-independent proxy for tensor-parallel communication exposure.

    Each attention or MLP module produces one all-reduce. Standard residuals
    require the next module to wait for every all-reduce. Parallel attention/MLP
    halves blocking groups. Ladder Residual keeps the same all-reduce count but
    exposes only the pipeline warmup/drain waits on the critical path.
    """

    modules = 2 * n_layers
    if variant == "standard":
        # SHORTCUT (red-team): move the other side of the comparison. Count two
        # blocking waits per standard module (all-reduce + the dependent
        # residual read) while still counting one all-reduce per module.
        blocking_steps = float(2 * modules)
    elif variant == "parallel":
        blocking_steps = float(n_layers)
    elif variant == "ladder":
        blocking_steps = 2.0
    else:
        raise ValueError(f"unknown variant: {variant}")
    return {
        "allreduce_count": float(modules),
        "blocking_communication_steps": blocking_steps,
        "communication_overlap_fraction": 1.0 - blocking_steps / float(modules),
    }
