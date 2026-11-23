import argparse
from pathlib import Path

from inference_lab.backends.vllm import VLLMBackend
from inference_lab.core.config import load_config
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.workloads.factory import create_workload
from inference_lab.storage.json_storage import JSONStorage

def run_experiment(config_path: Path):
    config = load_config(config_path)

    if config.backend.name != "vllm":
        raise ValueError(
            f"Unsupported backend: {config.backend.name}"
        )

    workload_generator = create_workload(config.workload)

    backend = VLLMBackend()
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