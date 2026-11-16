import time

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import ExperimentResult
from inference_lab.workloads.base import WorkloadGenerator


class ExperimentRunner:
    """Runs an experiment using a workload generator and backend."""

    def run(
        self,
        config: ExperimentConfig,
        backend: InferenceBackend,
        workload_generator: WorkloadGenerator,
    ) -> ExperimentResult:
        """Generate a workload and execute the experiment."""

        # Generate requests before starting the backend.
        requests = workload_generator.generate(config.workload)

        start_time = time.perf_counter()

        backend.start(config)

        try:
            responses = backend.generate(requests)
            metrics = backend.get_metrics()

        finally:
            backend.shutdown()

        duration = time.perf_counter() - start_time

        return ExperimentResult(
            experiment_name=config.experiment.name,
            responses=responses,
            metrics=metrics,
            duration_seconds=duration,
        )