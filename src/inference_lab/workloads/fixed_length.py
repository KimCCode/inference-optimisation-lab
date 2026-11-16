
from inference_lab.core.config import WorkloadConfig
from inference_lab.core.types import GenerationRequest


class FixedLengthWorkload:
    """Generates requests with a fixed number of input tokens."""

    def __init__(
        self,
        tokenizer,
        prompt_seed: str = "The quick brown fox jumps over the lazy dog.",
    ):
        self.tokenizer = tokenizer
        self.prompt_seed = prompt_seed

    def _count_tokens(self, text: str) -> int:
        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False,
            )
        )

    def _build_prompt(self, target_length: int) -> str:
        """Construct a prompt containing exactly target_length tokens."""

        if target_length <= 0:
            raise ValueError("target_length must be positive")

        text = self.prompt_seed

        if not text:
            raise ValueError("prompt_seed cannot be empty")

        # Repeat the seed until we have enough tokens.
        while self._count_tokens(text) < target_length:
            text += " " + self.prompt_seed

        # Binary search for a character prefix with the target
        # number of tokens.
        low = 0
        high = len(text)

        while low < high:
            mid = (low + high) // 2

            if self._count_tokens(text[:mid]) < target_length:
                low = mid + 1
            else:
                high = mid

        # Check nearby character boundaries because tokenisation
        # can change at whitespace and character boundaries.
        start = max(0, low - 10)
        end = min(len(text), low + 10)

        for length in range(start, end + 1):
            candidate = text[:length]

            if self._count_tokens(candidate) == target_length:
                return candidate

        raise ValueError(
            f"Could not construct a prompt with exactly "
            f"{target_length} tokens."
        )

    def generate(
        self,
        config: WorkloadConfig,
    ) -> list[GenerationRequest]:

        prompt = self._build_prompt(config.input_length)

        return [
            GenerationRequest(
                request_id=f"request-{i:06d}",
                prompt=prompt,
                max_new_tokens=config.output_length,
                seed=i,
            )
            for i in range(config.num_requests)
        ]
