
import json

import pytest

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import (
    BenchmarkConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    WorkloadConfig,
)
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.core.types import (
    GenerationRequest,
    GenerationResponse,
)
from inference_lab.storage.json_storage import JSONStorage
from inference_lab.workloads.fixed_prompt import FixedPromptWorkload


class FakeBackend(InferenceBackend):
    """Fake backend for testing experiment execution and storage."""

    def __init__(self, fail_on_call=None):
        self.fail_on_call = fail_on_call
        self.generate_calls = 0
        self.started = False
        self.shutdown_called = False

    def start(self, config):
        self.started = True

    def generate(
        self,
        requests: list[GenerationRequest],
    ) -> list[GenerationResponse]:
        self.generate_calls += 1

        if self.generate_calls == self.fail_on_call:
            raise RuntimeError("Simulated generation failure")

        return [
            GenerationResponse(
                request_id=request.request_id,
                generated_text="Fake response",
                prompt_tokens=5,
                completion_tokens=10,
                finish_reason="stop",
            )
            for request in requests
        ]

    def get_metrics(self):
        return {
            "request_count": 2,
            "generation_time_seconds": 1.0,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "output_tokens_per_second": 20.0,
        }

    def shutdown(self):
        self.shutdown_called = True


@pytest.fixture
def config():
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="storage-integration-test"),
        model=ModelConfig(name="fake-model"),
        workload=WorkloadConfig(
            num_requests=2,
            concurrency=1,
            prompt="Test prompt",
            output_length=10,
        ),
        benchmark=BenchmarkConfig(
            warmup_requests=1,
            repetitions=3,
        ),
    )


@pytest.fixture
def storage(tmp_path):
    return JSONStorage(results_dir=tmp_path)


def get_experiment_data(results_dir):
    """Load the experiment manifest from the generated experiment directory."""

    experiment_dirs = list(results_dir.iterdir())
    assert len(experiment_dirs) == 1

    experiment_dir = experiment_dirs[0]

    with (experiment_dir / "experiment.json").open() as file:
        experiment_data = json.load(file)

    return experiment_dir, experiment_data


def test_successful_experiment_saves_all_repetitions(
    config,
    storage,
    tmp_path,
):
    backend = FakeBackend()
    workload = FixedPromptWorkload()

    runner = ExperimentRunner(storage=storage)

    result = runner.run(config, backend, workload)

    experiment_dir, experiment_data = get_experiment_data(tmp_path)

    # The experiment completed successfully.
    assert experiment_data["status"] == "completed"
    assert experiment_data["name"] == config.experiment.name

    # All measured repetitions were saved.
    repetitions_dir = experiment_dir / "repetitions"
    repetition_files = sorted(repetitions_dir.glob("repetition_*.json"))

    assert len(repetition_files) == config.benchmark.repetitions

    for i, repetition_file in enumerate(repetition_files, start=1):
        with repetition_file.open() as file:
            repetition_data = json.load(file)

        assert repetition_data["repetition"] == i
        assert repetition_data["metrics"]["output_tokens_per_second"] == 20.0

    # Warm-up plus three measured repetitions.
    assert backend.generate_calls == 4

    # Backend lifecycle completed.
    assert backend.started
    assert backend.shutdown_called

    # Returned result contains all measured repetitions.
    assert len(result.repetitions) == 3


def test_failed_experiment_preserves_completed_repetitions(
    config,
    storage,
    tmp_path,
):
    # Call 1 is warm-up.
    # Call 2 is repetition 1.
    # Call 3 is repetition 2, which fails.
    backend = FakeBackend(fail_on_call=3)
    workload = FixedPromptWorkload()

    runner = ExperimentRunner(storage=storage)

    with pytest.raises(
        RuntimeError,
        match="Simulated generation failure",
    ):
        runner.run(config, backend, workload)

    experiment_dir, experiment_data = get_experiment_data(tmp_path)

    # The experiment was marked as failed.
    assert experiment_data["status"] == "failed"
    assert experiment_data["error_message"] == "Simulated generation failure"

    # The first measured repetition was preserved.
    repetitions_dir = experiment_dir / "repetitions"
    repetition_files = sorted(repetitions_dir.glob("repetition_*.json"))

    assert len(repetition_files) == 1

    with repetition_files[0].open() as file:
        repetition_data = json.load(file)

    assert repetition_data["repetition"] == 1
    assert repetition_data["metrics"]["output_tokens_per_second"] == 20.0

    # Backend was shut down despite the generation failure.
    assert backend.shutdown_called
