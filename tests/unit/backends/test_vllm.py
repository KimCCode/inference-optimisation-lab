import sys
from types import SimpleNamespace

import pytest

from inference_lab.backends.vllm import VLLMBackend
from inference_lab.core.config import (
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    OptimizationConfig,
    PrefixCachingConfig,
    QuantizationConfig,
    SpeculativeDecodingConfig,
    WorkloadConfig,
)
from inference_lab.core.types import GenerationRequest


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
        }
    )


def test_generate_before_start_raises_error():
    backend = VLLMBackend()

    with pytest.raises(RuntimeError):
        backend.generate([])


def test_generate_with_mock_vllm(monkeypatch, config):
    class MockSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class MockLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def generate(self, prompts, sampling_params):
            return [
                SimpleNamespace(
                    prompt_token_ids=[1, 2, 3],
                    outputs=[
                        SimpleNamespace(
                            text="Hello there!",
                            token_ids=[4, 5],
                            finish_reason="stop",
                        )
                    ],
                )
                for _ in prompts
            ]

        def get_metrics(self):
            return []

    mock_vllm = SimpleNamespace(
        LLM=MockLLM,
        SamplingParams=MockSamplingParams,
    )

    monkeypatch.setitem(__import__("sys").modules, "vllm", mock_vllm)

    backend = VLLMBackend()
    backend.start(config)

    requests = [
        GenerationRequest(
            request_id="request-1",
            prompt="Hello",
        ),
        GenerationRequest(
            request_id="request-2",
            prompt="How are you?",
        ),
    ]

    responses = backend.generate(requests)

    assert len(responses) == 2
    assert responses[0].request_id == "request-1"
    assert responses[0].generated_text == "Hello there!"
    assert responses[0].prompt_tokens == 3
    assert responses[0].completion_tokens == 2

    metrics = backend.get_metrics()

    assert metrics["request_count"] == 2
    assert metrics["prompt_tokens"] == 6
    assert metrics["completion_tokens"] == 4

    backend.shutdown()

    with pytest.raises(RuntimeError):
        backend.generate(requests)


def test_backend_cannot_be_started_twice(monkeypatch, config):
    mock_vllm = SimpleNamespace(
        LLM=lambda **kwargs: object(),
        SamplingParams=lambda **kwargs: object(),
    )

    monkeypatch.setitem(__import__("sys").modules, "vllm", mock_vllm)

    backend = VLLMBackend()
    backend.start(config)

    with pytest.raises(RuntimeError):
        backend.start(config)


@pytest.mark.parametrize("enabled", [True, False])
def test_prefix_caching_configuration_is_passed_to_vllm(monkeypatch, enabled):
    captured_kwargs = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    fake_vllm = SimpleNamespace(
        LLM=FakeLLM,
        SamplingParams=object,
    )
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="prefix-caching-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            prefix_caching=PrefixCachingConfig(enabled=enabled)
        ),
    )

    backend = VLLMBackend()
    backend.start(config)

    assert captured_kwargs["enable_prefix_caching"] is enabled

    backend.shutdown()


@pytest.mark.parametrize("enabled", [True, False])
def test_speculative_decoding_configuration_is_passed_to_vllm(monkeypatch, enabled):
    captured_kwargs = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    fake_vllm = SimpleNamespace(
        LLM=FakeLLM,
        SamplingParams=object,
    )
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="speculative-decoding-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            speculative_decoding=SpeculativeDecodingConfig(
                enabled=enabled,
                draft_model="Qwen/Qwen3-0.6B" if enabled else None,
                num_speculative_tokens=5,
            )
        ),
    )

    backend = VLLMBackend()
    backend.start(config)

    if enabled:
        assert captured_kwargs["speculative_config"] == {
            "method": "draft_model",
            "model": "Qwen/Qwen3-0.6B",
            "num_speculative_tokens": 5,
        }
    else:
        assert "speculative_config" not in captured_kwargs

    backend.shutdown()


@pytest.mark.parametrize(
    "method",
    ["fp8_per_tensor", "fp8_per_block"],
)
def test_configure_quantization_returns_vllm_argument(method):
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="quantization-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            quantization=QuantizationConfig(
                enabled=True,
                method=method,
            )
        ),
    )

    backend = VLLMBackend()

    result = backend.configure_quantization(config)

    assert result == {"quantization": method}


def test_configure_quantization_when_disabled():
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="quantization-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
    )

    backend = VLLMBackend()

    result = backend.configure_quantization(config)

    assert result == {}


def test_configure_quantization_rejects_unsupported_method():
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="quantization-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            quantization=QuantizationConfig(
                enabled=True,
                method="unsupported",
            )
        ),
    )

    backend = VLLMBackend()

    with pytest.raises(ValueError, match="Unsupported vLLM quantization method"):
        backend.configure_quantization(config)


@pytest.mark.parametrize(
    "method",
    ["fp8_per_tensor", "fp8_per_block"],
)
def test_start_passes_quantization_to_vllm(monkeypatch, method):
    captured_kwargs = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    fake_vllm = SimpleNamespace(
        LLM=FakeLLM,
        SamplingParams=object,
    )

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="quantization-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            quantization=QuantizationConfig(
                enabled=True,
                method=method,
            )
        ),
    )

    backend = VLLMBackend()
    backend.start(config)

    assert captured_kwargs["quantization"] == method

    backend.shutdown()


def test_configure_speculative_decoding_ngram():
    backend = VLLMBackend()

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="ngram-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        optimizations=OptimizationConfig(
            speculative_decoding=SpeculativeDecodingConfig(
                enabled=True,
                method="ngram",
                num_speculative_tokens=4,
                prompt_lookup_min=2,
                prompt_lookup_max=5,
            )
        ),
        workload=WorkloadConfig(prompt="Hello"),
    )

    result = backend.configure_speculative_decoding(config)

    assert result == {
        "speculative_config": {
            "method": "ngram",
            "num_speculative_tokens": 4,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 5,
        }
    }


def test_ngram_does_not_require_draft_model():
    config = SpeculativeDecodingConfig(
        enabled=True,
        method="ngram",
        num_speculative_tokens=4,
        prompt_lookup_min=2,
        prompt_lookup_max=5,
    )

    assert config.draft_model is None
