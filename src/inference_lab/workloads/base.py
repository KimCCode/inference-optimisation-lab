from typing import Protocol

from inference_lab.core.config import WorkloadConfig
from inference_lab.core.types import GenerationRequest


class WorkloadGenerator(Protocol):
    """Interface for workload generators."""

    def generate(
        self,
        config: WorkloadConfig,
    ) -> list[GenerationRequest]:
        """Generate requests from a workload configuration."""
        ...
