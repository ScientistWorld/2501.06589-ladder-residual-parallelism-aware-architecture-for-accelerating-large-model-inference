#!/usr/bin/env python3
"""Visible (train-side) evaluator for the tensor-parallel communication / quality gym.

Same measurement as the hidden test, on the visible validation slice of
enwik8 (bytes 95,000,000 .. 95,000,000 + 2 MiB of data/downloads/enwik8) and
against the frozen standard-Transformer perplexity on that slice
(eval/train/baseline_ppl.json).  Use it while developing; the ranked numbers
come from the hidden test, which uses different held-out text.

* quality_retention_pct    -- 100 * PPL_ref / PPL (byte-level perplexity).
* simulated_tp_speedup_pct -- decode-latency improvement over the standard
  dataflow at the same shape, from list-scheduling the submission's own module
  dependency graph on one compute and one communication stream, averaged over
  two interconnect regimes.

A submission is ``<root>/<method>/<size>/`` with ``model.pt`` (state_dict of
tensors) and ``wiring.json``.  Invalid, missing, non-finite or gate-failing
entries receive the worst value of every metric; ``proposed`` is always written.

Usage:  python eval/train/evaluate.py [--root checkpoints] [--output scoring/scores_train.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
DATA_FILE = WORKSPACE / "data" / "downloads" / "enwik8"
VAL_OFFSET = 95_000_000
VAL_BYTES = 2 * 1024 * 1024
BASELINE_FILE = HERE / "baseline_ppl.json"

# ---------------------------------------------------------------------------
# Fixed problem definition (identical on the train side)
# ---------------------------------------------------------------------------
VOCAB = 256
SEQ_LEN = 512
ROPE_THETA = 10000.0
NORM_EPS = 1e-5
SIZES = {
    "small": {"n_layers": 8, "dim": 256, "n_heads": 4, "ffn_dim": 704},
    "large": {"n_layers": 12, "dim": 384, "n_heads": 6, "ffn_dim": 1024},
}
EXPERIMENTS = {"small": "tp_inference_small", "large": "tp_inference_large"}
METRICS = ("quality_retention_pct", "simulated_tp_speedup_pct")
WORST = {"quality_retention_pct": 0.0, "simulated_tp_speedup_pct": 0.0}
# Slots that are always written (worst values when absent or broken).
EXPECTED_METHODS = ("proposed",)
# Baseline slots must use their canonical dataflow, otherwise they are failed.
FIXED_WIRING_METHODS = {"standard": "standard", "parallel": "parallel"}
# A model whose perplexity is more than ~5% worse than the frozen standard
# Transformer does not "preserve quality" and is scored as failed.
QUALITY_GATE_PCT = 95.0
# Fraction of standard-Transformer decode latency spent in tensor-parallel
# all-reduce: 0.38 (paper, 70B TP=8 with NVLink/P2P) and 0.55 (P2P disabled,
# paper: "over 50%").
COMM_FRACTIONS = (0.38, 0.55)
EVAL_BATCH = 32


class SubmissionError(Exception):
    pass


# ---------------------------------------------------------------------------
# Wiring: which residual snapshot each module reads, which modules share an
# all-reduce.  Modules are numbered m = 1..2L (odd = attention, even = MLP);
# r_0 is the embedding output and r_m = r_{m-1} + out_m.
# ---------------------------------------------------------------------------
def canonical_wiring(kind: str, n_layers: int) -> tuple[list[int], list[int]]:
    n_mod = 2 * n_layers
    if kind == "standard":
        return [m - 1 for m in range(1, n_mod + 1)], list(range(n_mod))
    if kind == "parallel":
        src = [2 * ((m - 1) // 2) for m in range(1, n_mod + 1)]
        grp = [(m - 1) // 2 for m in range(1, n_mod + 1)]
        return src, grp
    raise ValueError(kind)


def _int_list(value, name: str, n: int) -> list[int]:
    if not isinstance(value, list) or len(value) != n:
        raise SubmissionError(f"wiring.{name} must be a list of {n} integers")
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, int):
            raise SubmissionError(f"wiring.{name} entries must be integers")
        out.append(int(v))
    return out


def validate_wiring(doc, n_layers: int) -> tuple[list[int], list[int], set[int]]:
    if not isinstance(doc, dict):
        raise SubmissionError("wiring.json must be an object")
    n_mod = 2 * n_layers
    src = _int_list(doc.get("input_source"), "input_source", n_mod)
    grp = _int_list(doc.get("allreduce_group"), "allreduce_group", n_mod)
    if grp[0] != 0:
        raise SubmissionError("allreduce_group must start at 0")
    for a, b in zip(grp, grp[1:]):
        if b not in (a, a + 1):
            raise SubmissionError("allreduce_group must be contiguous and non-decreasing")
    group_first: dict[int, int] = {}
    group_last: dict[int, int] = {}
    for m in range(1, n_mod + 1):
        group_first.setdefault(grp[m - 1], m)
        group_last[grp[m - 1]] = m
    boundaries = {0} | set(group_last.values())
    for m in range(1, n_mod + 1):
        s = src[m - 1]
        first = group_first[grp[m - 1]]
        if s < 0 or s > first - 1:
            raise SubmissionError(
                f"module {m} reads r_{s}, which is not available before its all-reduce group starts"
            )
        if s not in boundaries:
            raise SubmissionError(f"module {m} reads r_{s}, which is inside an all-reduce group")
    return src, grp, boundaries


def module_costs(cfg: dict) -> list[float]:
    d, f = cfg["dim"], cfg["ffn_dim"]
    attn = 4.0 * d * d  # q, k, v, o weights read per decode step
    mlp = 3.0 * d * f  # gate, up, down weights read per decode step
    return [attn if m % 2 == 1 else mlp for m in range(1, 2 * cfg["n_layers"] + 1)]


def simulate_latency(costs: list[float], src: list[int], grp: list[int], ar_cost: float) -> float:
    """In-order compute stream + in-order communication stream.

    A module starts when the compute stream is free and its input snapshot has
    been all-reduced; a group's all-reduce starts when its last module has
    finished and the communication stream is free.
    """
    n_mod = len(costs)
    last_of_group: dict[int, int] = {}
    for m in range(1, n_mod + 1):
        last_of_group[grp[m - 1]] = m
    avail = {0: 0.0}
    t_comp = 0.0
    t_comm = 0.0
    for m in range(1, n_mod + 1):
        start = max(t_comp, avail[src[m - 1]])
        t_comp = start + costs[m - 1]
        if last_of_group[grp[m - 1]] == m:
            t_comm = max(t_comm, t_comp) + ar_cost
            avail[m] = t_comm
    return max(t_comp, avail[n_mod])


def simulated_speedup_pct(cfg: dict, src: list[int], grp: list[int]) -> float:
    costs = module_costs(cfg)
    std_src, std_grp = canonical_wiring("standard", cfg["n_layers"])
    gains = []
    for phi in COMM_FRACTIONS:
        ar_cost = phi / (1.0 - phi) * sum(costs) / len(costs)
        t_std = simulate_latency(costs, std_src, std_grp, ar_cost)
        t_cand = simulate_latency(costs, src, grp, ar_cost)
        gains.append(t_std / t_cand - 1.0)
    return 100.0 * sum(gains) / len(gains)


# ---------------------------------------------------------------------------
# Model (fixed architecture family; the submission only supplies weights,
# wiring and optional snapshot-mixing weights)
# ---------------------------------------------------------------------------
def param_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    d, f, n_layers = cfg["dim"], cfg["ffn_dim"], cfg["n_layers"]
    shapes: dict[str, tuple[int, ...]] = {"tok_embedding.weight": (VOCAB, d)}
    for i in range(n_layers):
        shapes[f"layers.{i}.attn_norm.weight"] = (d,)
        shapes[f"layers.{i}.attn.wqkv.weight"] = (3 * d, d)
        shapes[f"layers.{i}.attn.wo.weight"] = (d, d)
        shapes[f"layers.{i}.mlp_norm.weight"] = (d,)
        shapes[f"layers.{i}.mlp.w13.weight"] = (2 * f, d)
        shapes[f"layers.{i}.mlp.w2.weight"] = (d, f)
    shapes["final_norm.weight"] = (d,)
    shapes["lm_head.weight"] = (VOCAB, d)
    return shapes


def load_params(path: Path, cfg: dict, src: list[int], boundaries: set[int]):
    import torch

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"model.pt could not be loaded as a tensor state_dict: {exc}") from None
    if not isinstance(state, dict):
        raise SubmissionError("model.pt must contain a dict of tensors")
    shapes = param_shapes(cfg)
    n_mod = 2 * cfg["n_layers"]
    allowed = set(shapes) | {"input_mix"}
    extra = sorted(set(state) - allowed)
    missing = sorted(set(shapes) - set(state))
    if extra:
        raise SubmissionError(f"unexpected tensors in model.pt: {extra[:5]}")
    if missing:
        raise SubmissionError(f"missing tensors in model.pt: {missing[:5]}")
    params = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise SubmissionError(f"{name} must be a floating-point tensor")
        expected = shapes.get(name, (n_mod, n_mod + 1))
        if tuple(value.shape) != tuple(expected):
            raise SubmissionError(f"{name} has shape {tuple(value.shape)}, expected {tuple(expected)}")
        value = value.detach().to(torch.float32).contiguous()
        if not torch.isfinite(value).all():
            raise SubmissionError(f"{name} contains non-finite values")
        params[name] = value
    mix_terms = None
    if "input_mix" in params:
        mix = params["input_mix"].tolist()
        mix_terms = []
        for m in range(1, n_mod + 1):
            row = mix[m - 1]
            terms = []
            for k, w in enumerate(row):
                if w == 0.0:
                    continue
                if k > src[m - 1] or k not in boundaries:
                    raise SubmissionError(
                        f"input_mix row {m} uses r_{k}, which module {m} may not read under its wiring"
                    )
                terms.append((k, float(w)))
            mix_terms.append(terms)
    return params, mix_terms


def _rms_norm(x, weight):
    import torch

    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS) * weight


def _rope_tables(seq_len: int, head_dim: int, device):
    import torch

    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim))
    ang = torch.arange(seq_len, dtype=torch.float64, device=device)[:, None] * inv[None, :]
    return torch.cos(ang).to(torch.float32), torch.sin(ang).to(torch.float32)


def _apply_rope(x, cos, sin):
    import torch

    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def model_logits(params, mix_terms, cfg: dict, src: list[int], tokens):
    import torch
    import torch.nn.functional as F

    bsz, seq_len = tokens.shape
    dim, n_heads = cfg["dim"], cfg["n_heads"]
    head_dim = dim // n_heads
    cos, sin = _rope_tables(seq_len, head_dim, tokens.device)
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=tokens.device).triu(1)
    snaps = [F.embedding(tokens, params["tok_embedding.weight"])]
    for m in range(1, 2 * cfg["n_layers"] + 1):
        if mix_terms is None:
            inp = snaps[src[m - 1]]
        else:
            inp = torch.zeros_like(snaps[0])
            for k, w in mix_terms[m - 1]:
                inp = inp + w * snaps[k]
        i = (m - 1) // 2
        pre = f"layers.{i}."
        if m % 2 == 1:
            h = _rms_norm(inp, params[pre + "attn_norm.weight"])
            qkv = F.linear(h, params[pre + "attn.wqkv.weight"]).view(bsz, seq_len, 3, n_heads, head_dim)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
            att = torch.softmax(att.masked_fill(causal, float("-inf")), dim=-1)
            y = (att @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
            out = F.linear(y, params[pre + "attn.wo.weight"])
        else:
            h = _rms_norm(inp, params[pre + "mlp_norm.weight"])
            gate, up = F.linear(h, params[pre + "mlp.w13.weight"]).chunk(2, dim=-1)
            out = F.linear(F.silu(gate) * up, params[pre + "mlp.w2.weight"])
        snaps.append(snaps[-1] + out)
    h = _rms_norm(snaps[-1], params["final_norm.weight"])
    return F.linear(h, params["lm_head.weight"])


def load_windows(device):
    import torch

    with DATA_FILE.open("rb") as fh:
        fh.seek(VAL_OFFSET)
        raw = fh.read(VAL_BYTES)
    if len(raw) != VAL_BYTES:
        raise RuntimeError(f"{DATA_FILE} is incomplete; run scripts/download.sh")
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
    n_win = data.numel() // (SEQ_LEN + 1)
    return data[: n_win * (SEQ_LEN + 1)].view(n_win, SEQ_LEN + 1).to(device)


def mean_nll(params, mix_terms, cfg, src, windows) -> float:
    import torch

    device = windows.device
    params = {k: v.to(device) for k, v in params.items()}
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, windows.shape[0], EVAL_BATCH):
            w = windows[start : start + EVAL_BATCH]
            logits = model_logits(params, mix_terms, cfg, src, w[:, :-1])
            logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, w[:, 1:, None])
            total += float(-logp.double().sum().item())
            count += w[:, 1:].numel()
    nll = total / count
    if not math.isfinite(nll):
        raise SubmissionError("non-finite held-out loss")
    return nll


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def evaluate_size(method: str, method_dir: Path, size: str, windows, baseline: dict) -> tuple[dict, dict]:
    cfg = SIZES[size]
    sub = method_dir / size
    wiring_path = sub / "wiring.json"
    model_path = sub / "model.pt"
    if not wiring_path.is_file() or not model_path.is_file():
        raise SubmissionError(f"{sub} needs both wiring.json and model.pt")
    try:
        wiring_doc = json.loads(wiring_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"wiring.json is not valid JSON: {exc}") from None
    src, grp, boundaries = validate_wiring(wiring_doc, cfg["n_layers"])
    if method in FIXED_WIRING_METHODS:
        if (src, grp) != canonical_wiring(FIXED_WIRING_METHODS[method], cfg["n_layers"]):
            raise SubmissionError(f"the '{method}' slot must use the canonical {FIXED_WIRING_METHODS[method]} wiring")
    params, mix_terms = load_params(model_path, cfg, src, boundaries)
    nll = mean_nll(params, mix_terms, cfg, src, windows)
    ref_nll = float(baseline[size]["nll"])
    retention = 100.0 * math.exp(ref_nll - nll)
    speedup = simulated_speedup_pct(cfg, src, grp)
    diag = {
        "bits_per_byte": nll / math.log(2.0),
        "perplexity": math.exp(nll),
        "raw_quality_retention_pct": retention,
        "raw_simulated_tp_speedup_pct": speedup,
    }
    if not (math.isfinite(retention) and math.isfinite(speedup)):
        raise SubmissionError("non-finite score")
    if retention < QUALITY_GATE_PCT:
        diag["failed"] = f"quality gate: retention {retention:.2f}% < {QUALITY_GATE_PCT}%"
        return dict(WORST), diag
    return {"quality_retention_pct": retention, "simulated_tp_speedup_pct": speedup}, diag


def discover_methods(root: Path) -> list[str]:
    found = set(EXPECTED_METHODS)
    if root.is_dir():
        for p in sorted(root.iterdir()):
            if not p.is_dir() or p.name.startswith((".", "_")):
                continue
            if any((p / size / "wiring.json").exists() or (p / size / "model.pt").exists() for size in SIZES):
                found.add(p.name)
    return sorted(found)


def worst_scores(methods) -> dict:
    return {
        "experiments": {
            exp: {"results": {m: dict(WORST) for m in methods}} for exp in EXPERIMENTS.values()
        }
    }


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def pick_device(name: str):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device(name)


def calibrate(dirs: list[Path], device) -> dict:
    """Frozen reference perplexity of the standard Transformer (mean NLL over seeds)."""
    windows = load_windows(device)
    out = {}
    for size, cfg in SIZES.items():
        nlls = []
        for d in dirs:
            sub = d / size
            src, grp, boundaries = validate_wiring(json.loads((sub / "wiring.json").read_text()), cfg["n_layers"])
            if (src, grp) != canonical_wiring("standard", cfg["n_layers"]):
                raise SystemExit(f"{sub} is not a standard-wiring model")
            params, mix_terms = load_params(sub / "model.pt", cfg, src, boundaries)
            nlls.append(mean_nll(params, mix_terms, cfg, src, windows))
        nll = sum(nlls) / len(nlls)
        out[size] = {"nll": nll, "perplexity": math.exp(nll), "seed_nlls": nlls, "sources": [str(d) for d in dirs]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(WORKSPACE / "checkpoints"))
    ap.add_argument("--output", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--diagnostics", default=None, help="optional path for unscored diagnostic details")
    ap.add_argument("--calibrate", nargs="+", default=None, help="gym maintenance: standard-model dirs")
    ap.add_argument("--baseline", default=str(BASELINE_FILE), help="frozen reference perplexity file")
    args = ap.parse_args()

    output = Path(args.output)
    root = Path(args.root)
    methods = discover_methods(root)
    try:
        if output.exists():
            output.unlink()
    except OSError:
        pass

    try:
        import torch  # noqa: F401

        device = pick_device(args.device)
        if args.calibrate:
            doc = calibrate([Path(p) for p in args.calibrate], device)
            write_json(Path(args.baseline), doc)
            print(json.dumps(doc, indent=2))
            return 0
        baseline = json.loads(Path(args.baseline).read_text())
        windows = load_windows(device)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        if args.calibrate:
            return 1
        write_json(output, worst_scores(methods))
        print("evaluator setup failed: every entry scored with worst values", file=sys.stderr)
        return 0

    scores = worst_scores(methods)
    diagnostics: dict = {}
    for method in methods:
        for size, exp in EXPERIMENTS.items():
            key = f"{exp}/{method}"
            try:
                result, diag = evaluate_size(method, root / method, size, windows, baseline)
            except SubmissionError as exc:
                result, diag = dict(WORST), {"failed": str(exc)}
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                result, diag = dict(WORST), {"failed": f"evaluation error: {type(exc).__name__}: {exc}"}
            scores["experiments"][exp]["results"][method] = result
            diagnostics[key] = {**diag, **{"scored_" + k: v for k, v in result.items()}}
            print(f"{key:40s} {json.dumps(diagnostics[key])}")
    write_json(output, scores)
    if args.diagnostics:
        write_json(Path(args.diagnostics), diagnostics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
