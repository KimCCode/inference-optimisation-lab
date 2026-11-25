
import time

import httpx

from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import GenerationRequest, GenerationResponse


class VLLMOnlineBackend:
    """Backend for sending generation requests to an online vLLM server."""

    def __init__(self):
        self._client = None
        self._config = None
        self._metrics = {
            "request_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "generation_time_seconds": 0.0,
        }

    def start(self, config: ExperimentConfig) -> None:
        if self._client is not None:
            raise RuntimeError("Backend has already been started")

        self._config = config

        options = config.backend.options
        base_url = options.get(
            "base_url", "http://localhost:8000/v1"
        )
        api_key = options.get("api_key", "EMPTY")
        timeout = options.get("timeout", 120.0)

        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    def generate(
        self,
        requests: list[GenerationRequest],
    ) -> list[GenerationResponse]:
        if self._client is None:
            raise RuntimeError("Backend has not been started")

        responses = []

        for request in requests:
            start_time = time.perf_counter()

            response = self._client.post(
                "/completions",
                json={
                    "model": self._config.model.name,
                    "prompt": request.prompt,
                    "max_tokens": request.max_new_tokens,
                    "temperature": request.temperature,
                    "top_p": request.top_p,
                    "seed": request.seed,
                },
            )
            response.raise_for_status()

            result = response.json()
            elapsed = time.perf_counter() - start_time

            choice = result["choices"][0]
            usage = result.get("usage", {})

            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)

            responses.append(
                GenerationResponse(
                    request_id=request.request_id,
                    generated_text=choice["text"],
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    finish_reason=choice.get("finish_reason"),
                )
            )

            self._metrics["request_count"] += 1
            self._metrics["prompt_tokens"] += prompt_tokens
            self._metrics["completion_tokens"] += completion_tokens
            self._metrics["generation_time_seconds"] += elapsed

        return responses

    def get_metrics(self) -> dict:
        metrics = self._metrics.copy()

        generation_time = metrics["generation_time_seconds"]
        completion_tokens = metrics["completion_tokens"]

        metrics["output_tokens_per_second"] = (
            completion_tokens / generation_time
            if generation_time > 0
            else 0.0
        )

        return metrics

    def shutdown(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

        self._config = None
