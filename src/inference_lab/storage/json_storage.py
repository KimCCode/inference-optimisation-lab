
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import ExperimentResult, RepetitionResult
from inference_lab.storage.base import ResultStorage


class JSONStorage(ResultStorage):
    """Persist experiment results as JSON files."""

    def __init__(self, results_dir: str | Path = "results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def create_experiment(
        self,
        experiment_id: str,
        config: ExperimentConfig,
        environment: dict[str, Any],
    ) -> Path:
        experiment_dir = self.results_dir / experiment_id
        experiment_dir.mkdir(parents=True, exist_ok=False)

        repetitions_dir = experiment_dir / "repetitions"
        repetitions_dir.mkdir()

        now = self._timestamp()

        experiment_data = {
            "experiment_id": experiment_id,
            "name": config.experiment.name,
            "status": "running",
            "created_at": now,
            "started_at": now,
            "finished_at": None,
            "duration_seconds": None,
            "config": config.model_dump(mode="json"),
            "environment": environment,
            "aggregate_metrics": {},
            "error_message": None,
        }

        self._write_json(
            experiment_dir / "experiment.json",
            experiment_data,
        )

        return experiment_dir

    def save_repetition(
        self,
        experiment_id: str,
        result: RepetitionResult,
    ) -> None:
        experiment_dir = self._get_experiment_dir(experiment_id)

        repetition_data = {
            "repetition": result.repetition,
            "metrics": result.metrics,
        }

        repetition_path = (
            experiment_dir
            / "repetitions"
            / f"repetition_{result.repetition}.json"
        )

        self._write_json(repetition_path, repetition_data)

    def complete_experiment(
        self,
        experiment_id: str,
        result: ExperimentResult,
    ) -> None:
        experiment_path = self._get_experiment_dir(
            experiment_id
        ) / "experiment.json"

        experiment_data = self._read_json(experiment_path)

        experiment_data.update({
            "status": "completed",
            "finished_at": self._timestamp(),
            "duration_seconds": result.duration_seconds,
            "aggregate_metrics": result.metrics,
        })

        self._write_json(experiment_path, experiment_data)

    def fail_experiment(
        self,
        experiment_id: str,
        error: str,
    ) -> None:
        experiment_path = self._get_experiment_dir(
            experiment_id
        ) / "experiment.json"

        experiment_data = self._read_json(experiment_path)

        experiment_data.update({
            "status": "failed",
            "finished_at": self._timestamp(),
            "error_message": error,
        })

        self._write_json(experiment_path, experiment_data)

    def _get_experiment_dir(self, experiment_id: str) -> Path:
        experiment_dir = self.results_dir / experiment_id

        if not experiment_dir.is_dir():
            raise FileNotFoundError(
                f"Experiment not found: {experiment_id}"
            )

        return experiment_dir

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        temporary_path = path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, allow_nan=False)

        temporary_path.replace(path)
