
from dataclasses import dataclass


@dataclass
class GenerationRequest:
    """A single request submitted to an inference backend."""

    request_id: str
    prompt: str
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int | None = None


@dataclass
class GenerationResponse:
    """The normalised response returned by an inference backend."""

    request_id: str
    generated_text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


@dataclass
class RepetitionResult:
    repetition: int
    responses: list[GenerationResponse]
    metrics: dict[str, object]


@dataclass
class ExperimentResult:
    experiment_name: str
    repetitions: list[RepetitionResult]
    metrics: dict[str, dict[str, float]]
    duration_seconds: float
