
from abc import ABC, abstractmethod

from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import GenerationRequest, GenerationResponse


class InferenceBackend(ABC):

    @abstractmethod
    def start(self, config: ExperimentConfig) -> None:
        """Initialise the inference backend."""
        pass

    @abstractmethod
    def generate(
        self,
        requests: list[GenerationRequest],
    ) -> list[GenerationResponse]:
        """Generate responses for a collection of requests."""
        pass

    @abstractmethod
    def get_metrics(self) -> dict:
        """Return metrics collected during inference."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Release backend resources."""
        pass
