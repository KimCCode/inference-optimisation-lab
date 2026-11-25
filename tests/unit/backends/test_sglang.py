import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from inference_lab.backends.sglang import SGLangBackend
from inference_lab.core.config import (
    BackendConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    OptimizationConfig,
    PrefixCachingConfig,
    QuantizationConfig,
    WorkloadConfig,
    SpeculativeDecodingConfig,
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
                "dtype": "bfloat16",
                "max_model_len": 4096,
            },
            "backend": {
                "name": "sglang",
            },
            "workload": {
                "type": "fixed_prompt",
                "prompt": "Explain speculative decoding.",
            },
        }
    )


def test_generate_before_start_raises_error():
    backend = SGLangBackend()

    with pytest.raises(RuntimeError):
        backend.generate([])


def test_generate_with_mock_sglang(monkeypatch, config):
    mock_engine = MagicMock()

    mock_engine.generate.return_value = [
        {
            "text": "Hello there!",
            "meta_info": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "finish_reason": {"type": "stop"},
            },
        },
        {
            "text": "I am doing well!",
            "meta_info": {
                "prompt_tokens": 4,
                "completion_tokens": 4,
                "finish_reason": {"type": "stop"},
            },
        },
    ]

    mock_sglang = SimpleNamespace(
        Engine=MagicMock(return_value=mock_engine),
    )

    monkeypatch.setitem(sys.modules, "sglang", mock_sglang)

    backend = SGLangBackend()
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

    assert responses[1].request_id == "request-2"
    assert responses[1].generated_text == "I am doing well!"
    assert responses[1].prompt_tokens == 4
    assert responses[1].completion_tokens == 4

    metrics = backend.get_metrics()

    assert metrics["request_count"] == 2
    assert metrics["prompt_tokens"] == 7
    assert metrics["completion_tokens"] == 6

    backend.shutdown()

    with pytest.raises(RuntimeError):
        backend.generate(requests)


def test_backend_cannot_be_started_twice(monkeypatch, config):
    mock_sglang = SimpleNamespace(
        Engine=MagicMock(return_value=MagicMock()),
    )

    monkeypatch.setitem(sys.modules, "sglang", mock_sglang)

    backend = SGLangBackend()
    backend.start(config)

    with pytest.raises(RuntimeError):
        backend.start(config)

    backend.shutdown()


def test_shutdown_releases_engine(monkeypatch, config):
    mock_engine = MagicMock()

    mock_sglang = SimpleNamespace(
        Engine=MagicMock(return_value=mock_engine),
    )

    monkeypatch.setitem(sys.modules, "sglang", mock_sglang)

    backend = SGLangBackend()
    backend.start(config)
    backend.shutdown()

    assert backend._engine is None


@pytest.mark.parametrize("enabled", [True, False])
def test_prefix_caching_configuration_is_passed_to_sglang(monkeypatch, enabled):
    captured_kwargs = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def shutdown(self):
            pass

    mock_sglang = SimpleNamespace(Engine=FakeEngine)
    monkeypatch.setitem(sys.modules, "sglang", mock_sglang)

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="prefix-caching-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        backend=BackendConfig(name="sglang"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            prefix_caching=PrefixCachingConfig(enabled=enabled),
        ),
    )

    backend = SGLangBackend()
    backend.start(config)

    assert captured_kwargs["disable_radix_cache"] is not enabled

    backend.shutdown()


@pytest.mark.parametrize(
    "method",
    ["fp8"],
)
def test_configure_quantization_returns_sglang_argument(method):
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

    backend = SGLangBackend()

    result = backend.configure_quantization(config)

    assert result == {"quantization": method}


def test_configure_quantization_when_disabled():
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="quantization-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
    )

    backend = SGLangBackend()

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
                method="fp8_per_tensor",
            )
        ),
    )

    backend = SGLangBackend()

    with pytest.raises(
        ValueError,
        match="Unsupported SGLang quantization method",
    ):
        backend.configure_quantization(config)


def test_start_passes_quantization_to_sglang(monkeypatch):
    captured_kwargs = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def shutdown(self):
            pass

    mock_sglang = SimpleNamespace(Engine=FakeEngine)
    monkeypatch.setitem(sys.modules, "sglang", mock_sglang)

    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="quantization-test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        backend=BackendConfig(name="sglang"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            quantization=QuantizationConfig(
                enabled=True,
                method="fp8",
            )
        ),
    )

    backend = SGLangBackend()
    backend.start(config)

    assert captured_kwargs["quantization"] == "fp8"

    backend.shutdown()


def test_configure_speculative_decoding_when_disabled(config):
    backend = SGLangBackend()

    assert backend.configure_speculative_decoding(config) == {}


def test_configure_speculative_decoding_draft_model(config):
    config.optimizations.speculative_decoding = (
        SpeculativeDecodingConfig(
            enabled=True,
            method="draft_model",
            draft_model="Qwen/Qwen3-0.6B",
            num_speculative_tokens=5,
        )
    )

    backend = SGLangBackend()
    result = backend.configure_speculative_decoding(config)

    assert result == {
        "speculative_algorithm": "STANDALONE",
        "speculative_draft_model_path": "Qwen/Qwen3-0.6B",
        "speculative_num_draft_tokens": 5,
    }


def test_configure_speculative_decoding_ngram(config):
    config.optimizations.speculative_decoding = (
        SpeculativeDecodingConfig(
            enabled=True,
            method="ngram",
            num_speculative_tokens=5,
            prompt_lookup_min=2,
            prompt_lookup_max=5,
        )
    )

    backend = SGLangBackend()
    result = backend.configure_speculative_decoding(config)

    assert result == {
        "speculative_algorithm": "NGRAM",
        "speculative_num_draft_tokens": 5,
        "speculative_ngram_min_match_window_size": 2,
        "speculative_ngram_max_match_window_size": 5,
    }


def test_configure_speculative_decoding_rejects_unsupported_method(config):
    config.optimizations.speculative_decoding = (
        SpeculativeDecodingConfig(
            enabled=True,
            method="unsupported",
        )
    )

    backend = SGLangBackend()

    with pytest.raises(ValueError, match="Unsupported SGLang"):
        backend.configure_speculative_decoding(config)