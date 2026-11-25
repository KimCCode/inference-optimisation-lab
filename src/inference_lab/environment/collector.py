import importlib.metadata
import platform
from typing import Any


class EnvironmentCollector:
    """Collect hardware and software metadata for an experiment."""

    def collect(self) -> dict[str, Any]:
        return {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "gpu": self._get_gpu_info(),
            "packages": {
                "torch": self._get_package_version("torch"),
                "vllm": self._get_package_version("vllm"),
            },
            "cuda_version": self._get_cuda_version(),
        }

    @staticmethod
    def _get_package_version(package: str) -> str | None:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _get_cuda_version() -> str | None:
        try:
            import torch

            return torch.version.cuda
        except ImportError:
            return None

    @staticmethod
    def _get_gpu_info() -> dict[str, Any] | None:
        try:
            import torch

            if not torch.cuda.is_available():
                return None

            devices = []

            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)

                devices.append(
                    {
                        "index": index,
                        "name": properties.name,
                        "memory_bytes": properties.total_memory,
                        "compute_capability": (
                            f"{properties.major}.{properties.minor}"
                        ),
                    }
                )

            return {"devices": devices}

        except ImportError:
            return None
