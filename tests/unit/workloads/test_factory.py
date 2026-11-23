
import pytest

from inference_lab.core.config import WorkloadConfig
from inference_lab.workloads.factory import create_workload
from inference_lab.workloads.fixed_prompt import FixedPromptWorkload
from inference_lab.workloads.shared_prefix import SharedPrefixWorkload


@pytest.mark.parametrize(
    ("workload_type", "expected_class"),
    [
        ("fixed_prompt", FixedPromptWorkload),
        ("shared_prefix", SharedPrefixWorkload),
    ],
)
def test_create_workload_returns_correct_generator(
    workload_type, expected_class
):
    config = WorkloadConfig(
        type=workload_type,
        num_requests=1,
        prompt="Hello" if workload_type == "fixed_prompt" else None,
        shared_prefix="Shared " if workload_type == "shared_prefix" else None,
        unique_suffixes=["world"] if workload_type == "shared_prefix" else [],
    )

    generator = create_workload(config)

    assert isinstance(generator, expected_class)
