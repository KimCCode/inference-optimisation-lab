
import time

from inference_lab.backends.base import InferenceBackend
from inference_lab.core.config import ExperimentConfig
from inference_lab.core.types import GenerationRequest, GenerationResponse


class VLLMBackend(InferenceBackend):
    """Inference backend using vLLM's offline Python API."""

    def __init__(self):
        self._llm = None
        self._sampling_params_cls = None
        self._metrics = {}

    def start(self, config: ExperimentConfig) -> None:
        """Initialise the vLLM engine using the experiment configuration."""

        if self._llm is not None:
            raise RuntimeError("vLLM backend is already running")

        # Import vLLM only when the backend is started.
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is not installed. Install it in a supported "
                "Linux/NVIDIA GPU environment."
            ) from exc

        engine_kwargs = {
            "model": config.model.name,
            "dtype": config.model.dtype,
            "max_model_len": config.model.max_model_len,
            "tensor_parallel_size": (
                config.optimizations.parallelism.tensor_parallel_size
            ),
            "pipeline_parallel_size": (
                config.optimizations.parallelism.pipeline_parallel_size
            ),
            "enable_prefix_caching": (
                config.optimizations.prefix_caching.enabled
            ),
            "disable_log_stats": False,
        }

        engine_kwargs.update(self.configure_speculative_decoding(config))
        engine_kwargs.update(self.configure_quantization(config))

        # Allow additional vLLM-specific engine settings.
        reserved_keys = set(engine_kwargs)
        conflicting_keys = reserved_keys.intersection(
            config.backend.options
        )

        if conflicting_keys:
            raise ValueError(
                f"Backend options cannot override core settings: "
                f"{sorted(conflicting_keys)}"
            )

        engine_kwargs.update(config.backend.options)

        self._llm = LLM(**engine_kwargs)
        self._sampling_params_cls = SamplingParams
        self._metrics = {}

    def generate(
        self,
        requests: list[GenerationRequest],
    ) -> list[GenerationResponse]:
        """Generate responses for a batch of requests."""

        if self._llm is None:
            raise RuntimeError("vLLM backend has not been started")

        if not requests:
            return []

        prompts = [request.prompt for request in requests]

        # Each request can have its own sampling parameters.
        sampling_params = [
            self._sampling_params_cls(
                max_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                seed=request.seed,
            )
            for request in requests
        ]

        start_time = time.perf_counter()

        outputs = self._llm.generate(
            prompts,
            sampling_params,
        )

        # self._print_prefix_cache_metrics()

        generation_time = time.perf_counter() - start_time

        responses = []

        for request, output in zip(requests, outputs, strict=True):
            generated = output.outputs[0]

            responses.append(
                GenerationResponse(
                    request_id=request.request_id,
                    generated_text=generated.text,
                    prompt_tokens=len(output.prompt_token_ids),
                    completion_tokens=len(generated.token_ids),
                    finish_reason=generated.finish_reason or "unknown",
                )
            )

        total_prompt_tokens = sum(
            response.prompt_tokens for response in responses
        )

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
        """Release references to the vLLM engine."""

        self._llm = None
        self._sampling_params_cls = None
        self._metrics = {}

    def _print_prefix_cache_metrics(self) -> None:
        """Print vLLM prefix-cache metrics for debugging."""

        metrics = self._llm.get_metrics()

        relevant_metrics = {
            "vllm:prefix_cache_hits",
            "vllm:prefix_cache_queries",
            "vllm:prompt_tokens_cached",
            "vllm:cache_config_info",
        }

        print("\n--- vLLM Cache Metrics ---")

        for metric in metrics:
            if metric.name not in relevant_metrics:
                continue

            print(f"\n{metric.name}: {metric.value}")

            if metric.name == "vllm:cache_config_info":
                print(f"Labels: {metric.labels}")

        print("--------------------------\n")

    def configure_quantization(self, config):
        quantization = config.optimizations.quantization

        if not quantization.enabled:
            return {}

        supported_methods = {"fp8_per_tensor", "fp8_per_block"}

        if quantization.method not in supported_methods:
            raise ValueError(
                f"Unsupported vLLM quantization method: {quantization.method}"
            )

        return {"quantization": quantization.method}

    def configure_speculative_decoding(self, config):
        speculative = config.optimizations.speculative_decoding

        if not speculative.enabled:
            return {}

        if speculative.method == "draft_model":
            return {
                "speculative_config": {
                    "method": "draft_model",
                    "model": speculative.draft_model,
                    "num_speculative_tokens": (
                        speculative.num_speculative_tokens
                    ),
                }
            }

        if speculative.method == "ngram":
            return {
                "speculative_config": {
                    "method": "ngram",
                    "num_speculative_tokens": (
                        speculative.num_speculative_tokens
                    ),
                    "prompt_lookup_min": speculative.prompt_lookup_min,
                    "prompt_lookup_max": speculative.prompt_lookup_max,
                }
            }

        raise ValueError(
            f"Unsupported speculative decoding method: {speculative.method}"
        )