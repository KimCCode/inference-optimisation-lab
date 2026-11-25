import argparse
from pathlib import Path

from inference_lab.backends.factory import create_backend
from inference_lab.core.config import load_config
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.storage.json_storage import JSONStorage
from inference_lab.workloads.factory import create_workload


def run_experiment(config_path: Path):
    config = load_config(config_path)
    workload_generator = create_workload(config.workload)
    backend = create_backend(config.backend.name)
    storage = JSONStorage(results_dir="results")
    runner = ExperimentRunner(storage=storage)

    return runner.run(
        config=config,
        backend=backend,
        workload_generator=workload_generator,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment YAML configuration",
    )

    args = parser.parse_args()

    result = run_experiment(args.config)

    print(result)


if __name__ == "__main__":
    main()
