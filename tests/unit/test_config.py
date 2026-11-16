
import pytest
from pydantic import ValidationError

from inference_lab.core.config import (
    ExperimentConfig,
    load_config,
)


@pytest.fixture
def valid_config():
    return {
        "experiment": {
            "name": "test-experiment",
            "seed": 42,
        },
        "model": {
            "name": "Qwen/Qwen3-4B",
            "dtype": "bfloat16",
            "max_model_len": 4096,
        },
        "workload": {
            "type": "fixed_prompt",
            "prompt": "Explain speculative decoding.",
        },
    }


def test_valid_config(valid_config):
    config = ExperimentConfig.model_validate(valid_config)

    assert config.experiment.name == "test-experiment"
    assert config.model.name == "Qwen/Qwen3-4B"
    assert config.backend.name == "vllm"
    assert config.workload.num_requests == 100


def test_invalid_dtype(valid_config):
    valid_config["model"]["dtype"] = "int4"

    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid_config)


def test_invalid_concurrency(valid_config):
    valid_config["workload"] = {
        "num_requests": 10,
        "concurrency": 20,
    }

    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid_config)


def test_speculative_decoding_requires_draft_model(valid_config):
    valid_config["optimizations"] = {
        "speculative_decoding": {
            "enabled": True,
        }
    }

    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid_config)


def test_unknown_config_field(valid_config):
    valid_config["model"]["unknown_field"] = "invalid"

    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid_config)


def test_load_config(tmp_path):
    config_file = tmp_path / "test.yaml"

    config_file.write_text(
        """
experiment:
  name: test-experiment

model:
  name: Qwen/Qwen3-4B

workload:
  type: fixed_prompt
  prompt: "Explain speculative decoding."
"""
    )

    config = load_config(config_file)

    assert config.experiment.name == "test-experiment"
    assert config.model.name == "Qwen/Qwen3-4B"
