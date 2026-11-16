import pytest

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.experiment import ExperimentRunner
from inference_lab.core.types import GenerationResponse
from inference_lab.workloads.fixed_length import FixedLengthWorkload


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(
        self,
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ):
        return "".join(token_ids)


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
    return ExperimentConfig.model_validate({
        "experiment": {
            "name": "baseline-test",
        },
        "model": {
            "name": "Qwen/Qwen3-4B",
        },
        "workload": {
            "type": "fixed_length",
            "num_requests": 3,
            "concurrency": 1,
            "input_length": 20,
            "output_length": 50,
        },
    })


def test_fixed_length_workload_runs_through_experiment_runner(config):
    workload = FixedLengthWorkload(CharacterTokenizer())
    backend = FakeBackend()
    runner = ExperimentRunner()

    result = runner.run(config, backend, workload)

    assert result.experiment_name == "baseline-test"
    assert len(result.responses) == 3
    assert result.metrics["request_count"] == 3

    assert all(
        len(response.generated_text) > 0
        for response in result.responses
    )

    assert backend.started
    assert backend.shutdown_called