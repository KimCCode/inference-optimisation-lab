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
    WorkloadConfig,
)
from inference_lab.core.types import GenerationRequest


def create_test_config(prefix_caching_enabled: bool = False):
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="sglang-test"),
        model=ModelConfig(
            name="Qwen/Qwen3-4B",
            dtype="bfloat16",
            max_model_len=4096,
        ),
        backend=BackendConfig(name="sglang"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(
            prefix_caching=PrefixCachingConfig(
                enabled=prefix_caching_enabled,
            ),
        ),
    )


def test_start_initialises_sglang(monkeypatch):
    config = ExperimentConfig(
        experiment=ExperimentMetadata(name="sglang-test"),
        model=ModelConfig(
            name="Qwen/Qwen3-4B",
            dtype="bfloat16",
            max_model_len=4096,
        ),
        backend=BackendConfig(name="sglang"),
        workload=WorkloadConfig(prompt="Hello"),
        optimizations=OptimizationConfig(),
    )

    mock_engine = MagicMock()

    mock_sglang = SimpleNamespace(Engine=MagicMock(return_value=mock_engine))

    monkeypatch.setitem(sys.modules, "sglang", mock_sglang)

    backend = SGLangBackend()
    backend.start(config)

    mock_sglang.Engine.assert_called_once()

    kwargs = mock_sglang.Engine.call_args.kwargs

    assert kwargs["model_path"] == config.model.name
    assert kwargs["dtype"] == config.model.dtype
    assert kwargs["context_length"] == config.model.max_model_len

    backend.shutdown()


def test_generate_returns_responses():
    backend = SGLangBackend()
    backend._engine = MagicMock()

    backend._engine.generate.return_value = [
        {
            "text": "Hello there!",
            "meta_info": {
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "finish_reason": {"type": "stop"},
            },
        }
    ]

    requests = [
        GenerationRequest(
            request_id="request-1",
            prompt="Hello",
            max_new_tokens=20,
            temperature=0.0,
            top_p=1.0,
            seed=42,
        )
    ]

    responses = backend.generate(requests)

    assert len(responses) == 1
    assert responses[0].request_id == "request-1"
    assert responses[0].generated_text == "Hello there!"
    assert responses[0].prompt_tokens == 5
    assert responses[0].completion_tokens == 3
    assert responses[0].finish_reason == "stop"

    assert backend.get_metrics()["request_count"] == 1


def test_generate_requires_started_backend():
    backend = SGLangBackend()

    with pytest.raises(RuntimeError, match="not been started"):
        backend.generate([])


def test_shutdown_releases_engine():
    backend = SGLangBackend()
    backend._engine = MagicMock()

    backend.shutdown()

    assert backend._engine is None


def test_generate_rejects_different_sampling_parameters():
    backend = SGLangBackend()
    backend._engine = MagicMock()

    requests = [
        GenerationRequest(
            request_id="request-1",
            prompt="Hello",
            max_new_tokens=20,
            temperature=0.0,
            top_p=1.0,
            seed=42,
        ),
        GenerationRequest(
            request_id="request-2",
            prompt="Hi",
            max_new_tokens=50,
            temperature=0.0,
            top_p=1.0,
            seed=42,
        ),
    ]

    with pytest.raises(ValueError, match="same sampling parameters"):
        backend.generate(requests)


def test_configure_prefix_caching_enabled():
    backend = SGLangBackend()

    config = create_test_config(
        prefix_caching_enabled=True,
    )

    result = backend.configure_prefix_caching(config)

    assert result == {
        "disable_radix_cache": False,
    }


def test_configure_prefix_caching_disabled():
    backend = SGLangBackend()

    config = create_test_config(
        prefix_caching_enabled=False,
    )

    result = backend.configure_prefix_caching(config)

    assert result == {
        "disable_radix_cache": True,
    }
