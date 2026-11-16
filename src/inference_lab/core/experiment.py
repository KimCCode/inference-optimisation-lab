import time

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import (
    ExperimentResult,
    GenerationRequest,
)


class ExperimentRunner:
    """Runs an experiment using a selected inference backend."""

    def run(
        self,
        config: ExperimentConfig,
        backend: InferenceBackend,
        requests: list[GenerationRequest],
    ) -> ExperimentResult:
        """Execute an experiment and return its results."""

        start_time = time.perf_counter()

        # Initialise the backend.
        backend.start(config)

        try:
            # Run inference.
            responses = backend.generate(requests)

            # Collect metrics before shutting down the backend.
            metrics = backend.get_metrics()

        finally:
            # Ensure resources are released, even if inference fails.
            backend.shutdown()

        duration = time.perf_counter() - start_time

        return ExperimentResult(
            experiment_name=config.experiment.name,
            responses=responses,
            metrics=metrics,
            duration_seconds=duration,
        )