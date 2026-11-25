
import pytest

from inference_lab.backends.online.vllm import VLLMOnlineBackend
from inference_lab.core.config import (
    BackendConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    WorkloadConfig,
)
from inference_lab.core.types import GenerationRequest


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [
                {
                    "text": "Hello there!",
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 3,
            },
        }


class FakeClient:
    def __init__(self, **kwargs):
        self.requests = []
        self.closed = False

    def post(self, url, json):
        self.requests.append({"url": url, "json": json})
        return FakeResponse()

    def close(self):
        self.closed = True


@pytest.fixture
def config():
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="online-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        backend=BackendConfig(
            name="vllm",
            options={
                "mode": "online",
                "base_url": "http://localhost:8000/v1",
            },
        ),
        workload=WorkloadConfig(prompt="Hello")
    )


@pytest.fixture
def generation_request():
    return GenerationRequest(
        request_id="request-1",
        prompt="Hello",
        max_new_tokens=10,
        temperature=0.7,
        top_p=0.9,
        seed=42,
    )


def test_generate_returns_response(monkeypatch, config, generation_request):
    fake_client = FakeClient()
    monkeypatch.setattr(
        "inference_lab.backends.online.vllm.httpx.Client",
        lambda **kwargs: fake_client,
    )

    backend = VLLMOnlineBackend()
    backend.start(config)

    responses = backend.generate([generation_request])

    assert len(responses) == 1
    assert responses[0].request_id == "request-1"
    assert responses[0].generated_text == "Hello there!"
    assert responses[0].prompt_tokens == 5
    assert responses[0].completion_tokens == 3
    assert responses[0].finish_reason == "stop"


def test_generate_sends_correct_request(monkeypatch, config, generation_request):
    fake_client = FakeClient()
    monkeypatch.setattr(
        "inference_lab.backends.online.vllm.httpx.Client",
        lambda **kwargs: fake_client,
    )

    backend = VLLMOnlineBackend()
    backend.start(config)
    backend.generate([generation_request])

    sent_request = fake_client.requests[0]

    assert sent_request["url"] == "/completions"
    assert sent_request["json"]["model"] == "Qwen/Qwen3-4B"
    assert sent_request["json"]["prompt"] == "Hello"
    assert sent_request["json"]["max_tokens"] == 10


def test_get_metrics(monkeypatch, config, generation_request):
    fake_client = FakeClient()
    monkeypatch.setattr(
        "inference_lab.backends.online.vllm.httpx.Client",
        lambda **kwargs: fake_client,
    )

    backend = VLLMOnlineBackend()
    backend.start(config)
    backend.generate([generation_request])

    metrics = backend.get_metrics()

    assert metrics["request_count"] == 1
    assert metrics["prompt_tokens"] == 5
    assert metrics["completion_tokens"] == 3
    assert metrics["generation_time_seconds"] > 0
    assert metrics["output_tokens_per_second"] > 0


def test_generate_before_start_raises_error(generation_request):
    backend = VLLMOnlineBackend()

    with pytest.raises(RuntimeError, match="not been started"):
        backend.generate([generation_request])


def test_shutdown_closes_client(monkeypatch, config):
    fake_client = FakeClient()
    monkeypatch.setattr(
        "inference_lab.backends.online.vllm.httpx.Client",
        lambda **kwargs: fake_client,
    )

    backend = VLLMOnlineBackend()
    backend.start(config)
    backend.shutdown()

    assert fake_client.closed
    assert backend._client is None
