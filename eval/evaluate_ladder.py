from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

MISSING_EQUIVALENCE_PENALTY = 1_000_000.0


def pct_improvement(baseline: float, value: float, higher_is_better: bool) -> float:
    if baseline == 0:
        return 0.0
    if higher_is_better:
        return 100.0 * (value - baseline) / baseline
    return 100.0 * (baseline - value) / baseline


def allreduce_preservation_pct(baseline: float, value: float) -> float:
    if baseline <= 0 or value <= 0:
        return 0.0
    return 100.0 * min(baseline, value) / max(baseline, value)


def discover_artifact_dirs() -> list[Path]:
    root = Path("checkpoints")
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "train_metrics.json").exists())


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--artifact-dir",
        action="append",
        dest="artifact_dirs",
        help="Artifact directory containing train_metrics.json; may be passed multiple times.",
    )
    p.add_argument("--output", default="scoring/scores.json")
    args = p.parse_args()

    artifact_dirs = [Path(p) for p in args.artifact_dirs] if args.artifact_dirs else discover_artifact_dirs()
    if not artifact_dirs:
        raise SystemExit("No artifact directories found. Pass --artifact-dir or create checkpoints/*/train_metrics.json.")

    scores = {"experiments": {}}
    for artifact_dir in artifact_dirs:
        with (artifact_dir / "train_metrics.json").open() as f:
            train = json.load(f)["results"]
        overlap_path = artifact_dir / "distributed_overlap.json"
        overlap = None
        ladder_equivalence = None
        if overlap_path.exists():
            with overlap_path.open() as f:
                overlap_doc = json.load(f)
            overlap = overlap_doc["results"]
            ladder_equivalence = overlap_doc.get("ladder_equivalence_max_abs")

        name = artifact_dir.name
        if name.endswith("_baseline"):
            name = name[: -len("_baseline")]
        label = "tiny"
        experiment_suffix = ""
        if name != "tiny_ladder":
            label = name.replace("tiny_ladder_", "")
            experiment_suffix = f"_{label}"

        standard = train["standard"]
        ladder = train.get("ladder")
        parallel = train.get("parallel")

        quality_results = {
            f"standard_transformer_{label}": {
                "quality_retention_pct": 100.0,
                "perplexity": standard["test_perplexity"],
                "parameter_count_M": standard["parameter_count"] / 1_000_000.0,
                "training_step_count_K": standard["train_steps"] / 1_000.0,
            }
        }
        if ladder:
            quality_results[f"ladder_transformer_{label}"] = {
                "quality_retention_pct": 100.0 * standard["test_perplexity"] / ladder["test_perplexity"],
                "perplexity": ladder["test_perplexity"],
                "parameter_count_M": ladder["parameter_count"] / 1_000_000.0,
                "training_step_count_K": ladder["train_steps"] / 1_000.0,
            }
        if parallel:
            quality_results[f"parallel_transformer_{label}"] = {
                "quality_retention_pct": 100.0 * standard["test_perplexity"] / parallel["test_perplexity"],
                "perplexity": parallel["test_perplexity"],
                "parameter_count_M": parallel["parameter_count"] / 1_000_000.0,
                "training_step_count_K": parallel["train_steps"] / 1_000.0,
            }

        if overlap and "ladder" in overlap:
            std_comm = overlap["standard"]
            lad_comm = overlap["ladder"]
            blocking_reduction = pct_improvement(
                std_comm["blocking_communication_steps"],
                lad_comm["blocking_communication_steps"],
                higher_is_better=False,
            )
        elif ladder:
            std_comm = standard
            lad_comm = ladder
            blocking_reduction = pct_improvement(
                std_comm["blocking_communication_steps"],
                lad_comm["blocking_communication_steps"],
                higher_is_better=False,
            )
        else:
            std_comm = standard
            lad_comm = None
            blocking_reduction = None

        overlap_results = {
            f"standard_transformer_{label}_tp2": {
                "blocking_communication_reduction_pct": 0.0,
                "communication_overlap_fraction": std_comm["communication_overlap_fraction"],
                "allreduce_count_preservation_pct": 100.0,
                "schedule_equivalence_max_abs": 0.0,
            }
        }
        if lad_comm:
            schedule_equivalence = (
                ladder_equivalence
                if overlap and "ladder" in overlap and ladder_equivalence is not None
                else MISSING_EQUIVALENCE_PENALTY
            )
            overlap_results[f"ladder_transformer_{label}_tp2"] = {
                "blocking_communication_reduction_pct": blocking_reduction,
                "communication_overlap_fraction": lad_comm["communication_overlap_fraction"],
                "allreduce_count_preservation_pct": allreduce_preservation_pct(
                    std_comm["allreduce_count"], lad_comm["allreduce_count"]
                ),
                "schedule_equivalence_max_abs": schedule_equivalence,
            }

        scores["experiments"][f"scaled_tensor_parallel_overlap{experiment_suffix}"] = {
            "results": overlap_results
        }
        scores["experiments"][f"scaled_pretraining_quality{experiment_suffix}"] = {
            "results": quality_results
        }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
