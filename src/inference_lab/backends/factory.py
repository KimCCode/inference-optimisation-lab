from inference_lab.backends.vllm import VLLMBackend
from inference_lab.backends.sglang import SGLangBackend
from inference_lab.backends.online.vllm import VLLMOnlineBackend
from inference_lab.core.config import ExperimentConfig


def create_backend(config: ExperimentConfig):
    backend_name = config.backend.name
    mode = config.backend.options.get("mode", "offline")

    if backend_name == "vllm":
        if mode == "online":
            return VLLMOnlineBackend()

        if mode == "offline":
            return VLLMBackend()

    if backend_name == "sglang":
        if mode == "online":
            raise ValueError("SGLang online backend is not implemented yet")

        if mode == "offline":
            return SGLangBackend()

    raise ValueError(
        f"Unsupported backend or mode: {backend_name}/{mode}"
    )