
import pytest

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.types import (
    GenerationRequest,
    GenerationResponse,
)


def test_backend_cannot_be_instantiated():
    with pytest.raises(TypeError):
        InferenceBackend()


def test_generation_request_defaults():
    request = GenerationRequest(
        request_id="request-1",
        prompt="Explain speculative decoding.",
    )

    assert request.max_new_tokens == 256
    assert request.temperature == 1.0
    assert request.top_p == 1.0
    assert request.seed is None


def test_generation_response():
    response = GenerationResponse(
        request_id="request-1",
        generated_text="Speculative decoding uses a draft model.",
        prompt_tokens=10,
        completion_tokens=8,
        finish_reason="stop",
    )

    assert response.request_id == "request-1"
    assert response.completion_tokens == 8
