from inference_lab.core.config import WorkloadConfig
from inference_lab.core.types import GenerationRequest


class FixedPromptWorkload:
    def generate(
        self,
        config: WorkloadConfig,
    ) -> list[GenerationRequest]:
        return [
            GenerationRequest(
                request_id=f"request-{i:06d}",
                prompt=config.prompt,
                max_new_tokens=config.output_length,
                seed=i,
            )
            for i in range(config.num_requests)
        ]
