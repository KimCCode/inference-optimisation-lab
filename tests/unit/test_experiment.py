import pytest

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.core.types import (
    GenerationRequest,
    GenerationResponse,
)


class FakeWorkloadGenerator:
    def __init__(self):
        self.generate_called = False

    def generate(self, config):
        self.generate_called = True

        return [
            GenerationRequest(
                request_id="request-1",
                prompt="Hello",
            )
        ]


class FakeBackend(InferenceBackend):
    """A lightweight backend for testing the experiment runner."""

    def __init__(self, should_fail=False):
        self.started = False
        self.shutdown_called = False
        self.should_fail = should_fail

    def start(self, config):
        self.started = True

    def generate(self, requests):
        if self.should_fail:
            raise RuntimeError("Simulated generation failure")

        return [
            GenerationResponse(
                request_id=request.request_id,
                generated_text="Test response",
                prompt_tokens=5,
                completion_tokens=2,
                finish_reason="stop",
            )
            for request in requests
        ]

    def get_metrics(self):
        return {
            "request_count": 1,
            "output_tokens_per_second": 100.0,
        }

    def shutdown(self):
        self.shutdown_called = True


@pytest.fixture
def config():
    return ExperimentConfig.model_validate(
        {
            "experiment": {
                "name": "test-experiment",
            },
            "model": {
                "name": "Qwen/Qwen3-4B",
            },
            "workload": {
                "type": "fixed_prompt",
                "prompt": "Explain speculative decoding.",
            },
            "benchmark": {
                "warmup_requests": 0,
                "repetitions": 1,
            },
        }
    )


def test_run_experiment(config):
    backend = FakeBackend()
    workload = FakeWorkloadGenerator()
    runner = ExperimentRunner()

    result = runner.run(config, backend, workload)

    assert workload.generate_called
    assert backend.started
    assert backend.shutdown_called

    assert result.experiment_name == "test-experiment"

    assert len(result.repetitions) == 1

    repetition = result.repetitions[0]
    assert len(repetition.responses) == 1
    assert repetition.responses[0].generated_text == "Test response"

    assert result.metrics["request_count"]["mean"] == 1
    assert result.duration_seconds >= 0


def test_backend_shutdown_when_generation_fails(config):
    backend = FakeBackend(should_fail=True)
    workload = FakeWorkloadGenerator()
    runner = ExperimentRunner()

    with pytest.raises(
        RuntimeError,
        match="Simulated generation failure",
    ):
        runner.run(config, backend, workload)

    assert workload.generate_called
    assert backend.started
    assert backend.shutdown_called


def test_backend_not_started_when_workload_generation_fails(config):
    class FailingWorkloadGenerator:
        def generate(self, config):
            raise ValueError("Workload generation failed")

    backend = FakeBackend()
    runner = ExperimentRunner()

    with pytest.raises(
        ValueError,
        match="Workload generation failed",
    ):
        runner.run(config, backend, FailingWorkloadGenerator())

    assert not backend.started
    assert not backend.shutdown_called


def test_aggregate_metrics():
    metrics = [
        {"output_tokens_per_second": 950.0},
        {"output_tokens_per_second": 1000.0},
        {"output_tokens_per_second": 980.0},
    ]

    result = ExperimentRunner._aggregate_metrics(metrics)

    assert result["output_tokens_per_second"]["mean"] == pytest.approx(976.6666667)
    assert result["output_tokens_per_second"]["median"] == 980.0
    assert result["output_tokens_per_second"]["min"] == 950.0
    assert result["output_tokens_per_second"]["max"] == 1000.0
