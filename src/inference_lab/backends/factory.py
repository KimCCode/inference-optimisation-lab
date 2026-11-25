
from inference_lab.backends.vllm import VLLMBackend
from inference_lab.backends.sglang import SGLangBackend


def create_backend(backend_name: str):
    if backend_name == "vllm":
        return VLLMBackend()

    if backend_name == "sglang":
        return SGLangBackend()

    raise ValueError(f"Unsupported backend: {backend_name}")
