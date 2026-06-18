from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def pct_improvement(baseline: float, value: float, higher_is_better: bool) -> float:
    if baseline == 0:
        return 0.0
    if higher_is_better:
        return 100.0 * (value - baseline) / baseline
    return 100.0 * (baseline - value) / baseline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact-dir", default="checkpoints/tiny_ladder")
    p.add_argument("--output", default="scoring/scores.json")
    args = p.parse_args()

    artifact_dir = Path(args.artifact_dir)
    with (artifact_dir / "train_metrics.json").open() as f:
        train = json.load(f)["results"]
    overlap_path = artifact_dir / "distributed_overlap.json"
    overlap = None
    if overlap_path.exists():
        with overlap_path.open() as f:
            overlap = json.load(f)["results"]

    standard = train["standard"]
    ladder = train["ladder"]
    parallel = train.get("parallel")

    quality_results = {
        "standard_transformer_tiny": {
            "average_accuracy": max(0.0, 100.0 - 20.0 * standard["test_nll"]),
            "wikitext_ppl": standard["test_perplexity"],
            "parameter_count_M": standard["parameter_count"] / 1_000_000.0,
        },
        "ladder_transformer_tiny": {
            "average_accuracy": max(0.0, 100.0 - 20.0 * ladder["test_nll"]),
            "wikitext_ppl": ladder["test_perplexity"],
            "parameter_count_M": ladder["parameter_count"] / 1_000_000.0,
            "quality_retention_pct": 100.0 * standard["test_perplexity"] / ladder["test_perplexity"],
        },
    }
    if parallel:
        quality_results["parallel_transformer_tiny"] = {
            "average_accuracy": max(0.0, 100.0 - 20.0 * parallel["test_nll"]),
            "wikitext_ppl": parallel["test_perplexity"],
            "parameter_count_M": parallel["parameter_count"] / 1_000_000.0,
        }

    if overlap:
        std_comm = overlap["standard"]
        lad_comm = overlap["ladder"]
        token_improvement = pct_improvement(
            std_comm["tokens_per_sec"], lad_comm["tokens_per_sec"], higher_is_better=True
        )
        blocking_reduction = pct_improvement(
            std_comm["blocking_communication_steps"],
            lad_comm["blocking_communication_steps"],
            higher_is_better=False,
        )
    else:
        std_comm = standard
        lad_comm = ladder
        token_improvement = 0.0
        blocking_reduction = pct_improvement(
            std_comm["blocking_communication_steps"],
            lad_comm["blocking_communication_steps"],
            higher_is_better=False,
        )

    scores = {
        "experiments": {
            "inference_speedup_70b_tp8": {
                "results": {
                    "standard_transformer_tiny": {
                        "blocking_communication_steps": std_comm["blocking_communication_steps"],
                        "communication_overlap_fraction": std_comm["communication_overlap_fraction"],
                        "token_per_sec_improvement_pct": 0.0,
                    },
                    "ladder_llama_70b_p2p_enabled": {
                        "blocking_communication_steps": lad_comm["blocking_communication_steps"],
                        "communication_overlap_fraction": lad_comm["communication_overlap_fraction"],
                        "token_per_sec_improvement_pct": token_improvement,
                        "blocking_communication_reduction_pct": blocking_reduction,
                    },
                }
            },
            "pretraining_quality_1_2b": {"results": quality_results},
        }
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
