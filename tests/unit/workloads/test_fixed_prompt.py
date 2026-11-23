from inference_lab.core.config import WorkloadConfig
from inference_lab.workloads.fixed_prompt import FixedPromptWorkload


def test_generates_requested_number_of_requests():
    config = WorkloadConfig(
        num_requests=3,
        prompt="Explain speculative decoding.",
        output_length=50,
    )

    workload = FixedPromptWorkload()
    requests = workload.generate(config)

    assert len(requests) == 3


def test_all_requests_use_same_prompt():
    config = WorkloadConfig(
        num_requests=3,
        prompt="Explain speculative decoding.",
        output_length=50,
    )

    requests = FixedPromptWorkload().generate(config)

    assert all(
        request.prompt == config.prompt
        for request in requests
    )


def test_request_metadata():
    config = WorkloadConfig(
        num_requests=3,
        prompt="Hello world.",
        output_length=50,
    )

    requests = FixedPromptWorkload().generate(config)

    assert requests[0].request_id == "request-000000"
    assert requests[1].request_id == "request-000001"
    assert requests[2].request_id == "request-000002"

    assert all(request.max_new_tokens == 50 for request in requests)
    assert [request.seed for request in requests] == [0, 1, 2]