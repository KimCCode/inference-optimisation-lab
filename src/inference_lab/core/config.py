
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConfigBase(BaseModel):
    """Base class for all experiment configuration models."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


class ExperimentMetadata(ConfigBase):
    name: str
    seed: int = 42


class ModelConfig(ConfigBase):
    name: str
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    max_model_len: int = Field(default=4096, gt=0)


class BackendConfig(ConfigBase):
    name: Literal["vllm", "pytorch", "sglang"] = "vllm"
    options: dict[str, Any] = Field(default_factory=dict)


class WorkloadConfig(ConfigBase):
    type: Literal["fixed_length"] = "fixed_length"
    num_requests: int = Field(default=100, gt=0)
    concurrency: int = Field(default=1, gt=0)
    input_length: int = Field(default=1024, gt=0)
    output_length: int = Field(default=256, gt=0)

    @model_validator(mode="after")
    def validate_concurrency(self):
        if self.concurrency > self.num_requests:
            raise ValueError(
                "concurrency cannot exceed num_requests"
            )
        return self


class PrefixCachingConfig(ConfigBase):
    enabled: bool = False


class SpeculativeDecodingConfig(ConfigBase):
    enabled: bool = False
    draft_model: str | None = None
    num_speculative_tokens: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def validate_draft_model(self):
        if self.enabled and not self.draft_model:
            raise ValueError(
                "draft_model is required when speculative decoding is enabled"
            )
        return self


class QuantizationConfig(ConfigBase):
    enabled: bool = False
    method: str | None = None

    @model_validator(mode="after")
    def validate_method(self):
        if self.enabled and not self.method:
            raise ValueError(
                "method is required when quantization is enabled"
            )
        return self


class ParallelismConfig(ConfigBase):
    tensor_parallel_size: int = Field(default=1, gt=0)
    pipeline_parallel_size: int = Field(default=1, gt=0)


class OptimizationConfig(ConfigBase):
    prefix_caching: PrefixCachingConfig = Field(
        default_factory=PrefixCachingConfig
    )
    speculative_decoding: SpeculativeDecodingConfig = Field(
        default_factory=SpeculativeDecodingConfig
    )
    quantization: QuantizationConfig = Field(
        default_factory=QuantizationConfig
    )
    parallelism: ParallelismConfig = Field(
        default_factory=ParallelismConfig
    )


class BenchmarkConfig(ConfigBase):
    warmup_requests: int = Field(default=5, ge=0)
    repetitions: int = Field(default=3, gt=0)


class ExperimentConfig(ConfigBase):
    experiment: ExperimentMetadata
    model: ModelConfig
    backend: BackendConfig = Field(default_factory=BackendConfig)
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    optimizations: OptimizationConfig = Field(
        default_factory=OptimizationConfig
    )
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment configuration from YAML."""

    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict):
        raise ValueError("Configuration file must contain a YAML mapping")

    return ExperimentConfig.model_validate(raw_config)
