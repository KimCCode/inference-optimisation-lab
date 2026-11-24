
import json
import sys
from pathlib import Path


def get_experiment_id(experiment_name: str) -> str:
    results_dir = Path("results")

    for manifest_path in results_dir.glob("*/experiment.json"):
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        if manifest["name"] == experiment_name:
            return manifest["experiment_id"]

    raise ValueError(f"Experiment not found: {experiment_name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/get_experiment_id.py <experiment-name>")
        sys.exit(1)

    try:
        experiment_id = get_experiment_id(sys.argv[1])
        print(experiment_id)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
