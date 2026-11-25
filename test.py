from inference_lab.workloads.fixed_length import FixedLengthWorkload

from inference_lab.core.config import WorkloadConfig


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(
        self,
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ):
        return "".join(token_ids)


config = WorkloadConfig(
    type="fixed_length",
    num_requests=10,
    concurrency=2,
    input_length=100,
    output_length=50,
)

workload = FixedLengthWorkload(CharacterTokenizer())
requests = workload.generate(config)

print(f"Generated {len(requests)} requests")
print(f"First prompt: {requests[0].prompt}")
print(f"First request ID: {requests[0].request_id}")
