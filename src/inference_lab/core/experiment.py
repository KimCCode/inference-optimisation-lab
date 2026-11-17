
import statistics
import time

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig, WorkloadConfig
from inference_lab.core.types import (
    ExperimentResult,
    RepetitionResult,
)
from inference_lab.workloads.base import WorkloadGenerator


class ExperimentRunner:
    def run(
        self,
        config: ExperimentConfig,
        backend: InferenceBackend,
        workload_generator: WorkloadGenerator,
    ) -> ExperimentResult:
        # Generate the measured workload before starting the backend.
        requests = workload_generator.generate(config.workload)

        # Generate a separate workload for warm-up.
        warmup_count = config.benchmark.warmup_requests
        warmup_requests = []

        if warmup_count > 0:
            warmup_config = WorkloadConfig.model_validate(
                {
                    **config.workload.model_dump(),
                    "num_requests": warmup_count,
                    "concurrency": min(
                        config.workload.concurrency,
                        warmup_count,
                    ),
                }
            )
            warmup_requests = workload_generator.generate(warmup_config)

        repetition_results = []

        start_time = time.perf_counter()

        backend.start(config)

        try:
            # Warm-up: execute requests but discard their results.
            if warmup_requests:
                backend.generate(warmup_requests)

            # Measured repetitions.
            for repetition in range(config.benchmark.repetitions):
                responses = backend.generate(requests)
                metrics = backend.get_metrics()

                repetition_results.append(
                    RepetitionResult(
                        repetition=repetition + 1,
                        responses=responses,
                        metrics=metrics,
                    )
                )

        finally:
            backend.shutdown()

        duration = time.perf_counter() - start_time

        aggregate_metrics = self._aggregate_metrics(
            [result.metrics for result in repetition_results]
        )

        return ExperimentResult(
            experiment_name=config.experiment.name,
            repetitions=repetition_results,
            metrics=aggregate_metrics,
            duration_seconds=duration,
        )

    @staticmethod
    def _aggregate_metrics(
        repetition_metrics: list[dict[str, object]],
    ) -> dict[str, dict[str, float]]:
        if not repetition_metrics:
            return {}

        # Only aggregate metrics present in every repetition.
        common_keys = set(repetition_metrics[0])

        for metrics in repetition_metrics[1:]:
            common_keys.intersection_update(metrics)

        aggregated = {}

        for key in common_keys:
            values = [
                metrics[key]
                for metrics in repetition_metrics
            ]

            # Ignore non-numeric values and booleans.
            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in values
            ):
                continue

            numeric_values = [float(value) for value in values]

            aggregated[key] = {
                "mean": statistics.fmean(numeric_values),
                "std": statistics.pstdev(numeric_values),
                "median": statistics.median(numeric_values),
                "min": min(numeric_values),
                "max": max(numeric_values),
            }

        return aggregated
