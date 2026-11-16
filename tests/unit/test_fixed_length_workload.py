import pytest

from inference_lab.core.config import WorkloadConfig
from inference_lab.workloads.fixed_length import FixedLengthWorkload


class CharacterTokenizer:
    """Simple tokenizer for testing workload generation."""

    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(
        self,
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ):
        return "".join(token_ids)


@pytest.fixture
def workload_config():
    return WorkloadConfig(
        type="fixed_length",
        num_requests=3,
        concurrency=1,
        input_length=20,
        output_length=50,
    )


def test_generates_requested_number_of_requests(workload_config):
    workload = FixedLengthWorkload(CharacterTokenizer())

    requests = workload.generate(workload_config)

    assert len(requests) == 3


def test_generates_exact_input_length(workload_config):
    tokenizer = CharacterTokenizer()
    workload = FixedLengthWorkload(tokenizer)

    requests = workload.generate(workload_config)

    for request in requests:
        assert len(tokenizer.encode(
            request.prompt,
            add_special_tokens=False,
        )) == 20


def test_request_metadata(workload_config):
    workload = FixedLengthWorkload(CharacterTokenizer())

    requests = workload.generate(workload_config)

    assert requests[0].request_id == "request-000000"
    assert requests[1].request_id == "request-000001"

    assert all(request.max_new_tokens == 50 for request in requests)
    assert [request.seed for request in requests] == [0, 1, 2]


def test_empty_prompt_seed_raises_error(workload_config):
    workload = FixedLengthWorkload(
        CharacterTokenizer(),
        prompt_seed="",
    )

    with pytest.raises(ValueError, match="produced no tokens"):
        workload.generate(workload_config)