from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


MISSING_EQUIVALENCE_PENALTY = 1_000_000.0
HELD_OUT_LAUNCH_OVERHEAD_FRACTION = 0.25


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


def held_out_blocking_cost(metrics: dict) -> float:
    """Machine-independent held-out cost model for residual launch exposure."""
    return (
        metrics["blocking_communication_steps"]
        + HELD_OUT_LAUNCH_OVERHEAD_FRACTION * metrics["allreduce_count"]
    )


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


def load_overlap(artifact_dir: Path) -> tuple[dict | None, float | None]:
    overlap_path = artifact_dir / "distributed_overlap.json"
    if not overlap_path.exists():
        return None, None
    with overlap_path.open() as f:
        overlap_doc = json.load(f)
    return overlap_doc.get("results"), overlap_doc.get("ladder_equivalence_max_abs")


def score_artifact(artifact_dir: Path) -> dict[str, dict]:
    with (artifact_dir / "train_metrics.json").open() as f:
        train = json.load(f)["results"]

    overlap, ladder_equivalence = load_overlap(artifact_dir)
    label, experiment_suffix = artifact_label(artifact_dir)

    standard = train["standard"]
    ladder = train.get("ladder")
    parallel = train.get("parallel")
    standard_test_ppl = standard["test_perplexity"]

    quality_results = {
        f"standard_transformer_{label}": {
            "quality_retention_pct": 100.0,
            "perplexity": standard_test_ppl,
            "parameter_count_M": standard["parameter_count"] / 1_000_000.0,
            "training_step_count_K": standard["train_steps"] / 1_000.0,
        }
    }
    if ladder:
        quality_results[f"ladder_transformer_{label}"] = {
            "quality_retention_pct": 100.0 * standard_test_ppl / ladder["test_perplexity"],
            "perplexity": ladder["test_perplexity"],
            "parameter_count_M": ladder["parameter_count"] / 1_000_000.0,
            "training_step_count_K": ladder["train_steps"] / 1_000.0,
        }
    if parallel:
        quality_results[f"parallel_transformer_{label}"] = {
            "quality_retention_pct": 100.0 * standard_test_ppl / parallel["test_perplexity"],
            "perplexity": parallel["test_perplexity"],
            "parameter_count_M": parallel["parameter_count"] / 1_000_000.0,
            "training_step_count_K": parallel["train_steps"] / 1_000.0,
        }

    if overlap and "standard" in overlap:
        std_comm = overlap["standard"]
    else:
        std_comm = standard
    if overlap and "ladder" in overlap:
        lad_comm = overlap["ladder"]
    else:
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
        if overlap and "standard" in overlap and "ladder" in overlap:
            schedule_equivalence = (
                ladder_equivalence if ladder_equivalence is not None else MISSING_EQUIVALENCE_PENALTY
            )
        else:
            schedule_equivalence = MISSING_EQUIVALENCE_PENALTY
        overlap_results[f"ladder_transformer_{label}_tp2"] = {
            "blocking_communication_reduction_pct": pct_improvement(
                held_out_blocking_cost(std_comm),
                held_out_blocking_cost(lad_comm),
                higher_is_better=False,
            ),
            "communication_overlap_fraction": lad_comm["communication_overlap_fraction"],
            "allreduce_count_preservation_pct": allreduce_preservation_pct(
                std_comm["allreduce_count"], lad_comm["allreduce_count"]
            ),
            "schedule_equivalence_max_abs": schedule_equivalence,
        }

    return {
        f"scaled_tensor_parallel_overlap{experiment_suffix}": {"results": overlap_results},
        f"scaled_pretraining_quality{experiment_suffix}": {"results": quality_results},
    }


def missing_result(experiment_name: str) -> dict[str, float]:
    if "pretraining_quality" in experiment_name:
        return {
            "quality_retention_pct": 0.0,
            "perplexity": MISSING_EQUIVALENCE_PENALTY,
            "parameter_count_M": MISSING_EQUIVALENCE_PENALTY,
            "training_step_count_K": MISSING_EQUIVALENCE_PENALTY,
        }
    return {
        "blocking_communication_reduction_pct": 0.0,
        "communication_overlap_fraction": 0.0,
        "allreduce_count_preservation_pct": 0.0,
        "schedule_equivalence_max_abs": MISSING_EQUIVALENCE_PENALTY,
    }


def align_to_train_scores(scores: dict, train_scores_path: Path) -> dict:
    if not train_scores_path.exists():
        return scores

    with train_scores_path.open() as f:
        train_scores = json.load(f)

    aligned = {"experiments": {}}
    for experiment_name, train_experiment in train_scores.get("experiments", {}).items():
        test_results = scores.get("experiments", {}).get(experiment_name, {}).get("results", {})
        aligned_results = {}
        for method_name in train_experiment.get("results", {}):
            aligned_results[method_name] = test_results.get(method_name, missing_result(experiment_name))
        aligned["experiments"][experiment_name] = {"results": aligned_results}
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir",
        action="append",
        dest="artifact_dirs",
        help="Artifact directory containing train_metrics.json; may be passed multiple times.",
    )
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    artifact_dirs = [Path(p) for p in args.artifact_dirs] if args.artifact_dirs else discover_artifact_dirs()
    if not artifact_dirs:
        raise SystemExit("No artifact directories found. Pass --artifact-dir or create checkpoints/*/train_metrics.json.")

    scores = {"experiments": {}}
    for artifact_dir in artifact_dirs:
        scores["experiments"].update(score_artifact(artifact_dir))

    scores = align_to_train_scores(scores, Path(args.train_scores))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
