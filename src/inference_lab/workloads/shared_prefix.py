
from inference_lab.core.config import WorkloadConfig
from inference_lab.core.types import GenerationRequest


class SharedPrefixWorkload:
    def generate(
        self, config: WorkloadConfig
    ) -> list[GenerationRequest]:
        if config.type != "shared_prefix":
            raise ValueError(
                "SharedPrefixWorkload requires shared_prefix configuration"
            )

        assert config.shared_prefix is not None

        return [
            GenerationRequest(
                request_id=f"request-{i:06d}",
                prompt=config.shared_prefix + suffix,
                max_new_tokens=config.output_length,
                seed=i,
            )
            for i, suffix in enumerate(config.unique_suffixes)
        ]
