
import statistics
import time
import uuid

from inference_lab.storage.base import ResultStorage
from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig, WorkloadConfig
from inference_lab.core.types import (
    ExperimentResult,
    RepetitionResult,
)
from inference_lab.workloads.base import WorkloadGenerator
from inference_lab.environment import EnvironmentCollector


class ExperimentRunner:
    def __init__(self, storage: ResultStorage | None = None):
        self.storage = storage


    def run(self, config, backend, workload_generator):
        requests = workload_generator.generate(config.workload)

        warmup_count = config.benchmark.warmup_requests
        warmup_requests = []

        if warmup_count > 0:
            warmup_data = config.workload.model_dump()

            warmup_data["num_requests"] = warmup_count
            warmup_data["concurrency"] = min(
                config.workload.concurrency,
                warmup_count,
            )

            if config.workload.type == "shared_prefix":
                warmup_data["unique_suffixes"] = (
                    config.workload.unique_suffixes[:warmup_count]
                )

            warmup_config = WorkloadConfig.model_validate(warmup_data)
            warmup_requests = workload_generator.generate(warmup_config)        

        experiment_id = str(uuid.uuid4())

        if self.storage is not None:
            environment = EnvironmentCollector().collect()
            self.storage.create_experiment(
                experiment_id=experiment_id,
                config=config,
                environment=environment,
            )

        repetition_results = []
        start_time = time.perf_counter()

        try:
            try:
                backend.start(config)

                if warmup_requests:
                    backend.generate(warmup_requests)

                for repetition in range(config.benchmark.repetitions):
                    responses = backend.generate(requests)
                    metrics = backend.get_metrics()

                    repetition_result = RepetitionResult(
                        repetition=repetition + 1,
                        responses=responses,
                        metrics=metrics,
                    )

                    repetition_results.append(repetition_result)

                    if self.storage is not None:
                        self.storage.save_repetition(
                            experiment_id,
                            repetition_result,
                        )

            finally:
                # Also attempt cleanup if backend startup fails partway through.
                backend.shutdown()

            duration = time.perf_counter() - start_time

            aggregate_metrics = self._aggregate_metrics(
                [result.metrics for result in repetition_results]
            )

            experiment_result = ExperimentResult(
                experiment_name=config.experiment.name,
                repetitions=repetition_results,
                metrics=aggregate_metrics,
                duration_seconds=duration,
            )

            if self.storage is not None:
                self.storage.complete_experiment(
                    experiment_id,
                    experiment_result,
                )

            return experiment_result

        except Exception as exc:
            if self.storage is not None:
                self.storage.fail_experiment(
                    experiment_id,
                    str(exc),
                )

            raise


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
