
import pytest

from inference_lab.backends.factory import create_backend
from inference_lab.backends.vllm import VLLMBackend
from inference_lab.backends.sglang import SGLangBackend
from inference_lab.backends.online.vllm import VLLMOnlineBackend
from inference_lab.core.config import (
    BackendConfig,
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    WorkloadConfig,
)


@pytest.fixture
def config():
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(prompt="Hello"),
    )


def test_create_vllm_backend(config):
    config.backend = BackendConfig(name="vllm")

    backend = create_backend(config)

    assert isinstance(backend, VLLMBackend)


def test_create_vllm_online_backend(config):
    config.backend = BackendConfig(
        name="vllm",
        options={"mode": "online"},
    )

    backend = create_backend(config)

    assert isinstance(backend, VLLMOnlineBackend)


def test_create_sglang_backend(config):
    config.backend = BackendConfig(name="sglang")

    backend = create_backend(config)

    assert isinstance(backend, SGLangBackend)


def test_create_sglang_online_backend_raises_error(config):
    config.backend = BackendConfig(
        name="sglang",
        options={"mode": "online"},
    )

    with pytest.raises(ValueError, match="SGLang online backend"):
        create_backend(config)


def test_create_unsupported_backend_raises_error(config):
    with pytest.raises(ValueError, match="Unsupported backend"):
        config.backend = BackendConfig.model_construct(
            name="unsupported",
            options={},
        )
        create_backend(config)
