
import argparse
import json
from pathlib import Path
from typing import Any


def load_experiment(directory: Path) -> dict[str, Any]:
    """Load an experiment.json file from an experiment directory."""
    path = directory / "experiment.json"

    if not path.exists():
        raise FileNotFoundError(f"Experiment file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_nested(data: dict, *keys: str) -> Any:
    """Retrieve a nested dictionary value."""
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)

    return data


def compare_settings(baseline: dict, candidate: dict) -> None:
    """Warn about differences that could affect comparability."""
    checks = {
        "Model": ("config", "model"),
        "Workload": ("config", "workload"),
        "Backend": ("config", "backend"),
        "Benchmark": ("config", "benchmark"),
        "GPU": ("environment", "gpu"),
        "PyTorch version": ("environment", "packages", "torch"),
        "vLLM version": ("environment", "packages", "vllm"),
        "CUDA version": ("environment", "cuda_version"),
    }

    differences = []

    for label, path in checks.items():
        baseline_value = get_nested(baseline, *path)
        candidate_value = get_nested(candidate, *path)

        if baseline_value != candidate_value:
            differences.append(label)

    if differences:
        print("\nWARNING: The following settings differ:")
        for difference in differences:
            print(f"  - {difference}")
        print("Results may not be directly comparable.")


def print_comparison(baseline: dict, candidate: dict) -> None:
    baseline_metrics = baseline.get("aggregate_metrics", {})
    candidate_metrics = candidate.get("aggregate_metrics", {})

    common_metrics = sorted(
        baseline_metrics.keys() & candidate_metrics.keys()
    )

    if not common_metrics:
        print("No common metrics to compare.")
        return

    print("\nExperiment Comparison")
    print("=" * 85)
    print(f"Baseline:  {baseline.get('name', 'Unknown')}")
    print(f"Candidate: {candidate.get('name', 'Unknown')}")
    print("-" * 85)

    header = (
        f"{'Metric':<30}"
        f"{'Baseline':>15}"
        f"{'Candidate':>15}"
        f"{'Change':>15}"
    )
    print(header)
    print("-" * 85)

    for metric in common_metrics:
        baseline_data = baseline_metrics[metric]
        candidate_data = candidate_metrics[metric]

        baseline_mean = baseline_data.get("mean")
        candidate_mean = candidate_data.get("mean")

        if not isinstance(baseline_mean, (int, float)):
            continue
        if not isinstance(candidate_mean, (int, float)):
            continue

        baseline_std = baseline_data.get("std", 0.0)
        candidate_std = candidate_data.get("std", 0.0)

        baseline_value = f"{baseline_mean:.2f} ± {baseline_std:.2f}"
        candidate_value = f"{candidate_mean:.2f} ± {candidate_std:.2f}"

        if baseline_mean != 0:
            change = (
                (candidate_mean - baseline_mean)
                / abs(baseline_mean)
                * 100
            )
            change_value = f"{change:+.2f}%"
        else:
            change_value = "N/A"

        print(
            f"{metric:<30}"
            f"{baseline_value:>15}"
            f"{candidate_value:>15}"
            f"{change_value:>15}"
        )

    print("=" * 85)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two inference experiments."
    )
    parser.add_argument("baseline", type=Path, help="Baseline experiment directory")
    parser.add_argument("candidate", type=Path, help="Candidate experiment directory")

    args = parser.parse_args()

    baseline = load_experiment(args.baseline)
    candidate = load_experiment(args.candidate)

    compare_settings(baseline, candidate)
    print_comparison(baseline, candidate)


if __name__ == "__main__":
    main()
