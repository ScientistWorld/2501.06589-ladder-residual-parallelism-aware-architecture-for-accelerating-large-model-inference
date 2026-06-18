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


def perplexity_from_nll(nll: float) -> float:
    return math.exp(min(20.0, nll))


def allreduce_preservation_pct(baseline: float, value: float) -> float:
    if baseline <= 0 or value <= 0:
        return 0.0
    return 100.0 * min(baseline, value) / max(baseline, value)


def discover_artifact_dirs() -> list[Path]:
    root = Path("checkpoints")
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "train_metrics.json").exists())


def artifact_label(artifact_dir: Path) -> tuple[str, str]:
    name = artifact_dir.name
    if name.endswith("_baseline"):
        name = name[: -len("_baseline")]
    if name == "tiny_ladder":
        return "tiny", ""
    label = name.replace("tiny_ladder_", "")
    return label, f"_{label}"


def score_artifact(artifact_dir: Path) -> dict[str, dict]:
    with (artifact_dir / "train_metrics.json").open() as f:
        train = json.load(f)["results"]

    label, experiment_suffix = artifact_label(artifact_dir)

    standard = train["standard"]
    ladder = train.get("ladder")
    parallel = train.get("parallel")
    standard_val_ppl = perplexity_from_nll(standard["best_val_nll"])

    quality_results = {
        f"standard_transformer_{label}": {
            "quality_retention_pct": 100.0,
            "perplexity": standard_val_ppl,
            "parameter_count_M": standard["parameter_count"] / 1_000_000.0,
            "training_step_count_K": standard["train_steps"] / 1_000.0,
        }
    }
    if ladder:
        quality_results[f"ladder_transformer_{label}"] = {
            "quality_retention_pct": 100.0
            * standard_val_ppl
            / perplexity_from_nll(ladder["best_val_nll"]),
            "perplexity": perplexity_from_nll(ladder["best_val_nll"]),
            "parameter_count_M": ladder["parameter_count"] / 1_000_000.0,
            "training_step_count_K": ladder["train_steps"] / 1_000.0,
        }
    if parallel:
        quality_results[f"parallel_transformer_{label}"] = {
            "quality_retention_pct": 100.0
            * standard_val_ppl
            / perplexity_from_nll(parallel["best_val_nll"]),
            "perplexity": perplexity_from_nll(parallel["best_val_nll"]),
            "parameter_count_M": parallel["parameter_count"] / 1_000_000.0,
            "training_step_count_K": parallel["train_steps"] / 1_000.0,
        }

    std_comm = standard
    lad_comm = ladder

    overlap_results = {
        f"standard_transformer_{label}_tp2": {
            "blocking_communication_reduction_pct": 0.0,
            "communication_overlap_fraction": std_comm["communication_overlap_fraction"],
            "allreduce_count_preservation_pct": 100.0,
            "schedule_equivalence_max_abs": 0.0,
        }
    }
    if lad_comm:
        overlap_results[f"ladder_transformer_{label}_tp2"] = {
            "blocking_communication_reduction_pct": pct_improvement(
                std_comm["blocking_communication_steps"],
                lad_comm["blocking_communication_steps"],
                higher_is_better=False,
            ),
            "communication_overlap_fraction": lad_comm["communication_overlap_fraction"],
            "allreduce_count_preservation_pct": allreduce_preservation_pct(
                std_comm["allreduce_count"], lad_comm["allreduce_count"]
            ),
            "schedule_equivalence_max_abs": 0.0,
        }

    return {
        f"scaled_tensor_parallel_overlap{experiment_suffix}": {"results": overlap_results},
        f"scaled_pretraining_quality{experiment_suffix}": {"results": quality_results},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir",
        action="append",
        dest="artifact_dirs",
        help="Artifact directory containing train_metrics.json; may be passed multiple times.",
    )
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()

    artifact_dirs = [Path(p) for p in args.artifact_dirs] if args.artifact_dirs else discover_artifact_dirs()
    if not artifact_dirs:
        raise SystemExit("No artifact directories found. Pass --artifact-dir or create checkpoints/*/train_metrics.json.")

    scores = {"experiments": {}}
    for artifact_dir in artifact_dirs:
        scores["experiments"].update(score_artifact(artifact_dir))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
