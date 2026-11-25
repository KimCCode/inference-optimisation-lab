import pytest

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.core.types import GenerationResponse
from inference_lab.workloads.fixed_prompt import FixedPromptWorkload


class FakeBackend(InferenceBackend):
    def start(self, config):
        self.started = True

    def generate(self, requests):
        return [
            GenerationResponse(
                request_id=request.request_id,
                generated_text="Test output",
                prompt_tokens=len(request.prompt),
                completion_tokens=2,
                finish_reason="stop",
            )
            for request in requests
        ]

    def get_metrics(self):
        return {"request_count": 3}

    def shutdown(self):
        self.shutdown_called = True


@pytest.fixture
def config():
    return ExperimentConfig.model_validate(
        {
            "experiment": {
                "name": "baseline-test",
            },
            "model": {
                "name": "Qwen/Qwen3-4B",
            },
            "workload": {
                "type": "fixed_prompt",
                "prompt": "Explain speculative decoding.",
                "num_requests": 3,
                "concurrency": 1,
                "output_length": 128,
            },
            "benchmark": {
                "warmup_requests": 0,
                "repetitions": 1,
            },
        }
    )


def test_fixed_prompt_workload_runs_through_experiment_runner(config):
    workload = FixedPromptWorkload()
    backend = FakeBackend()
    runner = ExperimentRunner()

    result = runner.run(config, backend, workload)

    assert result.experiment_name == "baseline-test"
    assert len(result.repetitions) == 1

    repetition = result.repetitions[0]

    assert len(repetition.responses) == 3
    assert repetition.metrics["request_count"] == 3

    assert all(len(response.generated_text) > 0 for response in repetition.responses)

    assert result.metrics["request_count"]["mean"] == 3

    assert backend.started
    assert backend.shutdown_called
