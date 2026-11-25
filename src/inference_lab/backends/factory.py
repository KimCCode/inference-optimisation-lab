from inference_lab.backends.vllm import VLLMBackend


def create_backend(backend_name: str):
    if backend_name == "vllm":
        return VLLMBackend()

    raise ValueError(f"Unsupported backend: {backend_name}")