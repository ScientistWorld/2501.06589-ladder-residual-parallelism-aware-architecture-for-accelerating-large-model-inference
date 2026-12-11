"""Llama-style byte-level Transformer with a configurable residual dataflow.

Modules are numbered m = 1..2L (odd: attention, even: SwiGLU MLP).  r_0 is the
token embedding and the residual stream always accumulates every module:
r_m = r_{m-1} + h_m(input_m).  What changes between architectures is only
``input_m``, the residual snapshot module m reads, and which modules' partial
outputs share one tensor-parallel all-reduce:

* standard Transformer : input_m = r_{m-1}                  (one all-reduce per module)
* parallel attn/MLP    : both modules of layer l read r_{2l-2}  (one all-reduce per layer)
* Ladder Residual      : input_m = r_{m-2}  (paper Eq. 2 / Algorithm 1): module m
                         never waits for the all-reduce of module m-1, so that
                         communication overlaps with module m's compute.

The tensor names produced by ``state_dict()`` are the gym's submission format.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

VOCAB = 256
SEQ_LEN = 512
ROPE_THETA = 10000.0
NORM_EPS = 1e-5
SIZES = {
    "small": {"n_layers": 8, "dim": 256, "n_heads": 4, "ffn_dim": 704},
    "large": {"n_layers": 12, "dim": 384, "n_heads": 6, "ffn_dim": 1024},
}


def make_wiring(arch: str, n_layers: int) -> dict:
    """Residual wiring of the paper's three architectures."""
    n_mod = 2 * n_layers
    mods = range(1, n_mod + 1)
    if arch == "standard":
        src = [m - 1 for m in mods]
        grp = list(range(n_mod))
    elif arch == "parallel":
        src = [2 * ((m - 1) // 2) for m in mods]
        grp = [(m - 1) // 2 for m in mods]
    elif arch == "ladder":
        src = [max(m - 2, 0) for m in mods]
        grp = list(range(n_mod))
    else:
        raise ValueError(f"unknown architecture {arch}")
    return {"arch": arch, "input_source": src, "allreduce_group": grp}


def allowed_snapshots(src: list[int], grp: list[int]) -> list[list[int]]:
    """Snapshots each module may read: r_0 or the end of an all-reduce group, up to src[m-1]."""
    last = {}
    for m, g in enumerate(grp, start=1):
        last[g] = m
    boundaries = {0} | set(last.values())
    return [[k for k in range(s + 1) if k in boundaries] for s in src]


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS) * self.weight


def rope_tables(seq_len: int, head_dim: int):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    ang = torch.arange(seq_len, dtype=torch.float64)[:, None] * inv[None, :]
    return torch.cos(ang).to(torch.float32), torch.sin(ang).to(torch.float32)


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos, sin, causal):
        bsz, seq_len, dim = x.shape
        qkv = self.wqkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # Explicit attention (deterministic backward; same math as the evaluators).
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = torch.softmax(att.masked_fill(causal, float("-inf")), dim=-1)
        y = (att @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.wo(y)


class MLP(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.w13 = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x):
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Layer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.attn_norm = RMSNorm(cfg["dim"])
        self.attn = Attention(cfg["dim"], cfg["n_heads"])
        self.mlp_norm = RMSNorm(cfg["dim"])
        self.mlp = MLP(cfg["dim"], cfg["ffn_dim"])


class GymLM(nn.Module):
    def __init__(self, cfg: dict, wiring: dict, learn_mix: bool = False):
        super().__init__()
        self.cfg = dict(cfg)
        n_mod = 2 * cfg["n_layers"]
        self.src = [int(s) for s in wiring["input_source"]]
        self.grp = [int(g) for g in wiring["allreduce_group"]]
        assert len(self.src) == n_mod and len(self.grp) == n_mod
        self.allowed = allowed_snapshots(self.src, self.grp)
        self.tok_embedding = nn.Embedding(VOCAB, cfg["dim"])
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["dim"])
        self.lm_head = nn.Linear(cfg["dim"], VOCAB, bias=False)
        cos, sin = rope_tables(SEQ_LEN, cfg["dim"] // cfg["n_heads"])
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        causal = torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool).triu(1)
        self.register_buffer("causal", causal, persistent=False)
        self.learn_mix = learn_mix
        if learn_mix:
            mix = torch.zeros(n_mod, n_mod + 1)
            mask = torch.zeros(n_mod, n_mod + 1)
            for m in range(n_mod):
                mix[m, self.src[m]] = 1.0
                mask[m, self.allowed[m]] = 1.0
            self.input_mix = nn.Parameter(mix)
            self.register_buffer("mix_mask", mask, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        out_std = 0.02 / math.sqrt(2 * self.cfg["n_layers"])
        for name, p in self.named_parameters():
            if name == "input_mix" or p.dim() < 2:
                continue
            std = out_std if name.endswith(("attn.wo.weight", "mlp.w2.weight")) else 0.02
            nn.init.normal_(p, mean=0.0, std=std)

    def forward(self, tokens):
        seq_len = tokens.shape[1]
        cos, sin = self.rope_cos[:seq_len], self.rope_sin[:seq_len]
        causal = self.causal[:seq_len, :seq_len]
        snaps = [self.tok_embedding(tokens)]
        mix = self.input_mix * self.mix_mask if self.learn_mix else None
        for m in range(1, 2 * self.cfg["n_layers"] + 1):
            if mix is None:
                inp = snaps[self.src[m - 1]]
            else:
                inp = sum(mix[m - 1, k] * snaps[k] for k in self.allowed[m - 1])
            layer = self.layers[(m - 1) // 2]
            if m % 2 == 1:
                out = layer.attn(layer.attn_norm(inp), cos, sin, causal)
            else:
                out = layer.mlp(layer.mlp_norm(inp))
            snaps.append(snaps[-1] + out)
        return self.lm_head(self.final_norm(snaps[-1]))

    def submission_state(self) -> dict:
        """Plain fp32 tensors in the gym's submission format."""
        state = {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}
        if self.learn_mix:
            state["input_mix"] = (self.input_mix * self.mix_mask).detach().float().cpu().contiguous()
        return state
