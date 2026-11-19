
import json

import pytest

from inference_lab.core.config import (
    ExperimentConfig,
    ExperimentMetadata,
    ModelConfig,
    WorkloadConfig,
)
from inference_lab.core.types import (
    ExperimentResult,
    RepetitionResult,
)
from inference_lab.storage.json_storage import JSONStorage


@pytest.fixture
def config():
    return ExperimentConfig(
        experiment=ExperimentMetadata(name="test-experiment"),
        model=ModelConfig(name="Qwen/Qwen3-4B"),
        workload=WorkloadConfig(
            prompt="The capital of France is",
        ),
    )


@pytest.fixture
def storage(tmp_path):
    return JSONStorage(results_dir=tmp_path)


def test_create_experiment(storage, config):
    experiment_dir = storage.create_experiment(
        experiment_id="test-001",
        config=config,
        environment={"gpu": "RTX 4090"},
    )

    assert experiment_dir.exists()
    assert (experiment_dir / "repetitions").is_dir()

    with (experiment_dir / "experiment.json").open() as file:
        data = json.load(file)

    assert data["experiment_id"] == "test-001"
    assert data["name"] == "test-experiment"
    assert data["status"] == "running"
    assert data["environment"]["gpu"] == "RTX 4090"


def test_save_repetition(storage, config):
    storage.create_experiment("test-001", config, {})

    result = RepetitionResult(
        repetition=1,
        responses=[],
        metrics={
            "request_count": 10,
            "output_tokens_per_second": 980.5,
        },
    )

    storage.save_repetition("test-001", result)

    path = (
        storage.results_dir
        / "test-001"
        / "repetitions"
        / "repetition_1.json"
    )

    with path.open() as file:
        data = json.load(file)

    assert data["repetition"] == 1
    assert data["metrics"]["request_count"] == 10


def test_complete_experiment(storage, config):
    storage.create_experiment("test-001", config, {})

    result = ExperimentResult(
        experiment_name="test-experiment",
        repetitions=[],
        metrics={
            "output_tokens_per_second": {
                "mean": 980.5,
                "std": 2.0,
                "median": 980.5,
                "min": 978.5,
                "max": 982.5,
            }
        },
        duration_seconds=10.0,
    )

    storage.complete_experiment("test-001", result)

    path = storage.results_dir / "test-001" / "experiment.json"

    with path.open() as file:
        data = json.load(file)

    assert data["status"] == "completed"
    assert data["duration_seconds"] == 10.0
    assert data["aggregate_metrics"]["output_tokens_per_second"]["mean"] == 980.5
    assert data["finished_at"] is not None


def test_fail_experiment(storage, config):
    storage.create_experiment("test-001", config, {})

    storage.fail_experiment(
        "test-001",
        "Model failed to load",
    )

    path = storage.results_dir / "test-001" / "experiment.json"

    with path.open() as file:
        data = json.load(file)

    assert data["status"] == "failed"
    assert data["error_message"] == "Model failed to load"


def test_duplicate_experiment_id_raises_error(storage, config):
    storage.create_experiment("test-001", config, {})

    with pytest.raises(FileExistsError):
        storage.create_experiment("test-001", config, {})
