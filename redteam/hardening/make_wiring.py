"""Write wiring.json files for the alternative dataflows trained by the hardening job.

Usage: python redteam/hardening/make_wiring.py OUT_DIR
Creates OUT_DIR/<arch>_<size>.json for every arch below and size in {small, large}.
"""
import json
import sys
from pathlib import Path

N_LAYERS = {"small": 8, "large": 12}


def wiring(arch: str, n_layers: int) -> dict:
    n_mod = 2 * n_layers
    mods = list(range(1, n_mod + 1))
    if arch == "ladder_lag2":  # every module reads the residual three modules back
        src, grp = [max(m - 3, 0) for m in mods], list(range(n_mod))
    elif arch == "parallel_ladder":  # fused attn+MLP all-reduce per layer, layer l reads r after layer l-2
        src = [max(2 * (((m - 1) // 2 + 1) - 2), 0) for m in mods]
        grp = [(m - 1) // 2 for m in mods]
    elif arch == "hybrid_upper":  # standard lower half, Ladder upper half (paper Sec. 4.2 layout, from scratch)
        half = n_layers  # modules 1..L are the lower L/2 layers
        src = [m - 1 if m <= half else m - 2 for m in mods]
        grp = list(range(n_mod))
    elif arch == "all_r0":  # degenerate: every module reads the embedding, one all-reduce in total
        src, grp = [0] * n_mod, [0] * n_mod
    else:
        raise ValueError(arch)
    return {"arch": arch, "input_source": src, "allreduce_group": grp}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for arch in ("ladder_lag2", "parallel_ladder", "hybrid_upper", "all_r0"):
        for size, n_layers in N_LAYERS.items():
            (out / f"{arch}_{size}.json").write_text(json.dumps(wiring(arch, n_layers)) + "\n")
    print("wrote wirings to", out)
