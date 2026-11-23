
from inference_lab.core.config import WorkloadConfig
from inference_lab.workloads.base import WorkloadGenerator
from inference_lab.workloads.fixed_prompt import FixedPromptWorkload
from inference_lab.workloads.shared_prefix import SharedPrefixWorkload


def create_workload(config: WorkloadConfig) -> WorkloadGenerator:
    """Create the workload generator specified by the configuration."""
    generators = {
        "fixed_prompt": FixedPromptWorkload,
        "shared_prefix": SharedPrefixWorkload,
    }

    generator_class = generators.get(config.type)

    if generator_class is None:
        raise ValueError(f"Unsupported workload type: {config.type}")

    return generator_class()
