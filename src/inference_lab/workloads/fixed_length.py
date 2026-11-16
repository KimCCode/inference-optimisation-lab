import math

from inference_lab.core.config import WorkloadConfig
from inference_lab.core.types import GenerationRequest
from transformers import PreTrainedTokenizerBase


class FixedLengthWorkload:
    """Generate a deterministic batch of fixed-length requests."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, prompt_seed: str = "The quick brown fox jumps over the lazy dog."):
        self.tokenizer = tokenizer
        self.prompt_seed = prompt_seed

    def generate(self, config: WorkloadConfig) -> list[GenerationRequest]:
        """Generate requests with a fixed number of input tokens."""

        token_ids = self.tokenizer.encode(
            self.prompt_seed,
            add_special_tokens=False,
        )

        if not token_ids:
            raise ValueError("Prompt seed produced no tokens")

        repetitions = math.ceil(config.input_length / len(token_ids))
        prompt_token_ids = (token_ids * repetitions)[:config.input_length]

        prompt = self.tokenizer.decode(
            prompt_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        # Ensure decoding and re-encoding did not change the token count.
        actual_length = len(
            self.tokenizer.encode(prompt, add_special_tokens=False)
        )

        if actual_length != config.input_length:
            raise ValueError(
                f"Could not produce an exact input length of "
                f"{config.input_length} tokens. Got {actual_length}. "
                "Try a different prompt seed or tokenizer."
            )

        return [
            GenerationRequest(
                request_id=f"request-{i:06d}",
                prompt=prompt,
                max_new_tokens=config.output_length,
                seed=i,
            )
            for i in range(config.num_requests)
        ]