
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import ExperimentResult, RepetitionResult


class ResultStorage(ABC):
    """Interface for persisting experiment results."""

    @abstractmethod
    def create_experiment(
        self,
        experiment_id: str,
        config: ExperimentConfig,
        environment: dict[str, Any],
    ) -> Path:
        """Create an experiment record and return its directory."""
        raise NotImplementedError

    @abstractmethod
    def save_repetition(
        self,
        experiment_id: str,
        result: RepetitionResult,
    ) -> None:
        """Persist an individual measured repetition."""
        raise NotImplementedError

    @abstractmethod
    def complete_experiment(
        self,
        experiment_id: str,
        result: ExperimentResult,
    ) -> None:
        """Mark an experiment as completed and save aggregate results."""
        raise NotImplementedError

    @abstractmethod
    def fail_experiment(
        self,
        experiment_id: str,
        error: str,
    ) -> None:
        """Mark an experiment as failed."""
        raise NotImplementedError
