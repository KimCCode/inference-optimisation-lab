import pytest

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.core.types import (
    GenerationRequest,
    GenerationResponse,
)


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
    return ExperimentConfig.model_validate({
        "experiment": {
            "name": "test-experiment",
        },
        "model": {
            "name": "Qwen/Qwen3-4B",
        },
    })


def test_run_experiment(config):
    backend = FakeBackend()
    runner = ExperimentRunner()

    requests = [
        GenerationRequest(
            request_id="request-1",
            prompt="Hello",
        )
    ]

    result = runner.run(config, backend, requests)

    assert backend.started
    assert backend.shutdown_called

    assert result.experiment_name == "test-experiment"
    assert len(result.responses) == 1
    assert result.responses[0].generated_text == "Test response"
    assert result.metrics["request_count"] == 1
    assert result.duration_seconds >= 0


def test_backend_shutdown_when_generation_fails(config):
    backend = FakeBackend(should_fail=True)
    runner = ExperimentRunner()

    requests = [
        GenerationRequest(
            request_id="request-1",
            prompt="Hello",
        )
    ]

    with pytest.raises(RuntimeError, match="Simulated generation failure"):
        runner.run(config, backend, requests)

    assert backend.started
    assert backend.shutdown_called