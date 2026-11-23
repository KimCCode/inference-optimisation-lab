
import pytest
from pydantic import ValidationError

from inference_lab.core.config import WorkloadConfig
from inference_lab.workloads.shared_prefix import SharedPrefixWorkload


@pytest.fixture
def workload_config():
    return WorkloadConfig(
        type="shared_prefix",
        num_requests=3,
        concurrency=1,
        shared_prefix="You are a technical assistant. Explain ",
        unique_suffixes=[
            "speculative decoding.",
            "prefix caching.",
            "quantisation.",
        ],
        output_length=128,
    )


def test_generates_correct_number_of_requests(workload_config):
    generator = SharedPrefixWorkload()

    requests = generator.generate(workload_config)

    assert len(requests) == 3


def test_all_requests_contain_shared_prefix(workload_config):
    generator = SharedPrefixWorkload()

    requests = generator.generate(workload_config)

    for request in requests:
        assert request.prompt.startswith(workload_config.shared_prefix)


def test_each_request_has_correct_unique_suffix(workload_config):
    generator = SharedPrefixWorkload()

    requests = generator.generate(workload_config)

    for request, suffix in zip(
        requests, workload_config.unique_suffixes, strict=True
    ):
        assert request.prompt == workload_config.shared_prefix + suffix


def test_request_ids_and_seeds_are_deterministic(workload_config):
    generator = SharedPrefixWorkload()

    requests = generator.generate(workload_config)

    for i, request in enumerate(requests):
        assert request.request_id == f"request-{i:06d}"
        assert request.seed == i


def test_output_length_is_propagated(workload_config):
    generator = SharedPrefixWorkload()

    requests = generator.generate(workload_config)

    for request in requests:
        assert request.max_new_tokens == 128


def test_rejects_incompatible_workload_type():
    generator = SharedPrefixWorkload()

    config = WorkloadConfig(
        type="fixed_prompt",
        num_requests=1,
        prompt="Hello",
    )

    with pytest.raises(ValueError, match="shared_prefix"):
        generator.generate(config)


def test_rejects_wrong_number_of_suffixes():
    with pytest.raises(ValidationError, match="unique_suffixes"):
        WorkloadConfig(
            type="shared_prefix",
            num_requests=3,
            shared_prefix="Shared prefix",
            unique_suffixes=["Suffix 1", "Suffix 2"],
        )
