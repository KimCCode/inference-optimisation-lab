
import pytest

from inference_lab.core.config import WorkloadConfig
from inference_lab.workloads.fixed_length import FixedLengthWorkload


class CharacterTokenizer:
    """Simple character-level tokenizer for testing."""

    def encode(self, text, add_special_tokens=False):
        return list(text)


@pytest.fixture
def tokenizer():
    return CharacterTokenizer()


@pytest.fixture
def workload_config():
    return WorkloadConfig(
        type="fixed_length",
        num_requests=3,
        concurrency=1,
        input_length=20,
        output_length=50,
    )


def test_generates_requested_number_of_requests(
    tokenizer, workload_config
):
    workload = FixedLengthWorkload(tokenizer)

    requests = workload.generate(workload_config)

    assert len(requests) == 3


def test_generates_exact_input_length(
    tokenizer, workload_config
):
    workload = FixedLengthWorkload(tokenizer)

    requests = workload.generate(workload_config)

    for request in requests:
        assert len(tokenizer.encode(
            request.prompt,
            add_special_tokens=False,
        )) == workload_config.input_length


def test_request_metadata(tokenizer, workload_config):
    workload = FixedLengthWorkload(tokenizer)

    requests = workload.generate(workload_config)

    assert requests[0].request_id == "request-000000"
    assert requests[1].request_id == "request-000001"

    assert all(
        request.max_new_tokens == 50
        for request in requests
    )
    assert [request.seed for request in requests] == [0, 1, 2]


@pytest.mark.parametrize("target_length", [1, 5, 20, 50, 128, 256])
def test_build_prompt_exact_length(tokenizer, target_length):
    workload = FixedLengthWorkload(tokenizer)

    prompt = workload._build_prompt(target_length)

    assert len(tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )) == target_length


def test_empty_prompt_seed_raises_error(tokenizer, workload_config):
    workload = FixedLengthWorkload(
        tokenizer,
        prompt_seed="",
    )

    with pytest.raises(ValueError, match="prompt_seed cannot be empty"):
        workload.generate(workload_config)


def test_non_positive_target_length_raises_error(tokenizer):
    workload = FixedLengthWorkload(tokenizer)

    with pytest.raises(ValueError, match="target_length must be positive"):
        workload._build_prompt(0)
