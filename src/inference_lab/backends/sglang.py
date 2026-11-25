import time

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import GenerationRequest, GenerationResponse


class SGLangBackend(InferenceBackend):
    """Inference backend using SGLang's offline Python API."""

    def __init__(self):
        self._engine = None
        self._metrics = {}

    def start(self, config: ExperimentConfig) -> None:
        """Initialise the SGLang engine."""

        if self._engine is not None:
            raise RuntimeError("SGLang backend is already running")

        try:
            import sglang as sgl
        except ImportError as exc:
            raise RuntimeError(
                "SGLang is not installed. Install it in a supported "
                "Linux/NVIDIA GPU environment."
            ) from exc

        engine_kwargs = {
            "model_path": config.model.name,
            "dtype": config.model.dtype,
            "context_length": config.model.max_model_len,
            "tp_size": (config.optimizations.parallelism.tensor_parallel_size),
        }

        engine_kwargs.update(self.configure_prefix_caching(config))
        engine_kwargs.update(self.configure_quantization(config))
        engine_kwargs.update(self.configure_speculative_decoding(config))

        # Allow additional SGLang-specific engine settings.
        reserved_keys = set(engine_kwargs)
        conflicting_keys = reserved_keys.intersection(config.backend.options)

        if conflicting_keys:
            raise ValueError(
                "Backend options cannot override core settings: "
                f"{sorted(conflicting_keys)}"
            )

        engine_kwargs.update(config.backend.options)

        self._engine = sgl.Engine(**engine_kwargs)
        self._metrics = {}

    def generate(
        self,
        requests: list[GenerationRequest],
    ) -> list[GenerationResponse]:
        """Generate responses for a batch of requests."""

        if self._engine is None:
            raise RuntimeError("SGLang backend has not been started")

        if not requests:
            return []

        # SGLang's offline API accepts a shared sampling configuration
        # for a batch. Ensure requests have matching parameters.
        first_request = requests[0]

        for request in requests[1:]:
            if (
                request.max_new_tokens != first_request.max_new_tokens
                or request.temperature != first_request.temperature
                or request.top_p != first_request.top_p
            ):
                raise ValueError(
                    "SGLang batch requests must use the same sampling parameters"
                )

        sampling_params = {
            "max_new_tokens": first_request.max_new_tokens,
            "temperature": first_request.temperature,
            "top_p": first_request.top_p,
        }

        # SGLang calls this sampling_seed rather than seed.
        if first_request.seed is not None:
            sampling_params["sampling_seed"] = first_request.seed

        prompts = [request.prompt for request in requests]

        start_time = time.perf_counter()

        outputs = self._engine.generate(
            prompts,
            sampling_params=sampling_params,
        )

        generation_time = time.perf_counter() - start_time

        responses = []

        for request, output in zip(requests, outputs, strict=True):
            meta_info = output["meta_info"]

            finish_reason = meta_info.get("finish_reason") or {}
            if isinstance(finish_reason, dict):
                finish_reason = finish_reason.get("type", "unknown")

            responses.append(
                GenerationResponse(
                    request_id=request.request_id,
                    generated_text=output["text"],
                    prompt_tokens=meta_info["prompt_tokens"],
                    completion_tokens=meta_info["completion_tokens"],
                    finish_reason=finish_reason,
                )
            )

        total_prompt_tokens = sum(response.prompt_tokens for response in responses)
        total_completion_tokens = sum(
            response.completion_tokens for response in responses
        )

        self._metrics = {
            "request_count": len(responses),
            "generation_time_seconds": generation_time,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "output_tokens_per_second": (
                total_completion_tokens / generation_time
                if generation_time > 0
                else 0.0
            ),
        }

        return responses

    def get_metrics(self) -> dict:
        """Return metrics from the most recent generation batch."""

        return self._metrics.copy()

    def shutdown(self) -> None:
        """Release SGLang engine resources."""

        if self._engine is not None:
            self._engine.shutdown()

        self._engine = None
        self._metrics = {}

    def configure_prefix_caching(self, config):
        prefix_caching = config.optimizations.prefix_caching
        # sglang enables prefix-caching by default
        return {"disable_radix_cache": not prefix_caching.enabled}

    def configure_quantization(self, config):
        quantization = config.optimizations.quantization

        if not quantization.enabled:
            return {}

        supported_methods = {"fp8"}

        if quantization.method not in supported_methods:
            raise ValueError(
                f"Unsupported SGLang quantization method: {quantization.method}"
            )

        return {"quantization": quantization.method}

    def configure_speculative_decoding(self, config):
        speculative = config.optimizations.speculative_decoding

        if not speculative.enabled:
            return {}

        if speculative.method == "draft_model":
            return {
                "speculative_algorithm": "STANDALONE",
                "speculative_draft_model_path": speculative.draft_model,
                "speculative_num_draft_tokens": (
                    speculative.num_speculative_tokens
                ),
            }

        if speculative.method == "ngram":
            return {
                "speculative_algorithm": "NGRAM",
                "speculative_num_draft_tokens": (
                    speculative.num_speculative_tokens
                ),
                "speculative_ngram_min_match_window_size": (
                    speculative.prompt_lookup_min
                ),
                "speculative_ngram_max_match_window_size": (
                    speculative.prompt_lookup_max
                ),
            }

        raise ValueError(
            f"Unsupported SGLang speculative decoding method: "
            f"{speculative.method}"
        )