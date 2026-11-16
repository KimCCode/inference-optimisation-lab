
import pytest

from inference_lab.core.config import WorkloadConfig
from inference_lab.models.tokenizer import load_tokenizer
from inference_lab.workloads.fixed_length import FixedLengthWorkload


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer("Qwen/Qwen3-4B")


@pytest.fixture
def workload_config():
    return WorkloadConfig(
        type="fixed_length",
        num_requests=3,
        concurrency=1,
        input_length=128,
        output_length=50,
    )


def test_generates_exact_input_length(tokenizer, workload_config):
    workload = FixedLengthWorkload(tokenizer)

    requests = workload.generate(workload_config)

    assert len(requests) == workload_config.num_requests

    for request in requests:
        token_count = len(
            tokenizer.encode(
                request.prompt,
                add_special_tokens=False,
            )
        )

        assert token_count == workload_config.input_length


@pytest.mark.parametrize("target_length", [1, 20, 128, 256, 512])
def test_build_prompt_exact_length(tokenizer, target_length):
    workload = FixedLengthWorkload(tokenizer)

    prompt = workload._build_prompt(target_length)

    assert len(
        tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )
    ) == target_length
