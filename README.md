# Inference Optimisation Lab

A modular framework for benchmarking and comparing LLM inference optimisations across different inference engines.

The project provides a consistent interface for running experiments, configuring inference backends, collecting performance metrics, and comparing optimisation strategies.

The initial focus is on understanding how inference optimisations affect generation throughput and latency, using real inference engines such as **vLLM** and **SGLang**.

## Features

- Multiple inference backends with a shared interface
- Config-driven experiment execution using YAML
- Reproducible experiments with configurable warm-up requests and repetitions
- Workload generation for fixed prompts and shared-prefix requests
- Performance metric collection and experiment result persistence
- Comparison of baseline and optimised inference configurations

### Supported backends

| Feature | vLLM | SGLang |
|---|---|---|
| Offline inference | Supported | Supported |
| Batch generation | Supported | Supported |
| Tensor parallelism | Supported | Supported |
| Pipeline parallelism | Supported | Not currently supported |
| Prefix caching | Supported | Supported (RadixAttention) |
| FP8 quantization | Supported | Supported |
| Draft-model speculative decoding | Supported | Supported |
| N-gram speculative decoding | Supported | Supported |

### Supported optimisations

**Prefix caching**

Reuses previously computed key-value (KV) cache entries when requests share a common prefix.

- vLLM: configured through `enable_prefix_caching`.
- SGLang: uses RadixAttention, which provides prefix-aware KV cache reuse. The cache can be disabled to establish a baseline.

**Speculative decoding**

Uses a draft model or another proposal mechanism to generate candidate tokens that are verified by the target model.

Supported methods:

- `draft_model`: uses a smaller draft model to propose tokens.
- `ngram`: uses matching n-grams from the prompt or previous context to propose tokens.

The configuration is shared across backends, with each backend translating it into its own engine-specific arguments.

**Quantization**

Reduces model weight precision to improve memory efficiency and potentially increase inference throughput.

The initial supported methods are:

- vLLM: `fp8_per_tensor` and `fp8_per_block`.
- SGLang: `fp8`.

Quantization support depends on the inference engine, model architecture, and available hardware.

## Architecture

The framework separates experiment configuration, workload generation, inference execution, metric collection, and result storage.

```text
YAML Configuration
       |
       v
Experiment Runner
       |
       +---- Workload Generation
       |
       +---- Inference Backend
       |        |
       |        +---- vLLM Backend
       |        |
       |        +---- SGLang Backend
       |
       +---- Metrics Collection
       |
       +---- Environment Collection
       |
       v
Experiment Storage
       |
       v
Result Comparison
```

### Core components

- **Experiment configuration:** Validates experiment settings and optimisation parameters.
- **Workloads:** Generates requests for different benchmarking scenarios.
- **Inference backends:** Provides a common interface for different inference engines.
- **Experiment runner:** Coordinates warm-up, benchmark repetitions, and metric aggregation.
- **Metrics collection:** Records request counts, token counts, generation time, and throughput.
- **Environment collection:** Captures information about the execution environment.
- **Storage:** Persists experiment results for later analysis.
- **Comparison:** Compares results from different experiments.

## Project structure

```text
src/
└── inference_lab/
    ├── backends/
    │   ├── __init__.py
    │   ├── base.py              # Abstract interface shared by all inference backends
    │   ├── factory.py           # Creates the configured inference backend
    │   ├── sglang.py            # SGLang engine integration and optimisation configuration
    │   └── vllm.py              # vLLM offline inference implementation
    ├── core/
    │   ├── __init__.py
    │   ├── config.py            # Pydantic models and YAML configuration loading
    │   ├── experiment.py        # Runs experiments, warmups, repetitions and aggregation
    │   └── types.py             # Shared request and response data structures
    ├── environment/
    │   ├── __init__.py
    │   └── collector.py         # Collects hardware, software and environment metadata
    ├── metrics/
    │   ├── __init__.py
    │   └── collector.py         # Collects and aggregates inference performance metrics
    ├── storage/
    │   ├── __init__.py
    │   ├── base.py              # Abstract interface for experiment result storage
    │   └── json_storage.py      # Saves experiment results and repetitions as JSON
    ├── workloads/
    │   ├── __init__.py
    │   ├── base.py              # Abstract interface for workload generators
    │   ├── factory.py           # Creates the configured workload generator
    │   ├── fixed_prompt.py      # Generates requests using fixed prompts
    │   └── shared_prefix.py     # Generates requests with a common prompt prefix
    └── run_experiment.py        # CLI entry point for running an experiment

configs/
└── experiments/
    ├── baseline.yaml            # Baseline inference configuration
    ├── prefix_caching.yaml      # Configuration for prefix caching experiments
    └── speculative_decoding.yaml # Configuration for speculative decoding experiments

scripts/
├── compare_experiments.py       # Compares metrics from two experiment results
└── get_experiment_id.py         # Retrieves an experiment ID by its name

tests/
├── unit/                        # Unit tests for individual components
└── integration/                 # Integration tests for complete experiment workflows

results/                         # Generated experiment results and metadata

DESIGN.md                        # Architecture and implementation decisions
PLAN.md                          # Project roadmap and planned features
README.md                        # Project documentation and usage instructions
pyproject.toml                   # Package metadata, dependencies and tooling configuration
```

## Installation

Create and activate a virtual environment:

```bash
uv venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
uv pip install -e ".[dev]"
```

Install the inference engine you want to benchmark separately.

For vLLM:

```bash
uv pip install vllm --torch-backend=auto
```

For SGLang:

```bash
uv pip install --prerelease=allow sglang
```

The inference engines have different hardware and dependency requirements. Refer to their installation documentation when setting up an environment.

## Running experiments

Experiments are configured using YAML files.

For example, a baseline SGLang experiment:

```yaml
experiment:
  name: sglang-baseline
  seed: 42

model:
  name: Qwen/Qwen3-4B
  dtype: bfloat16
  max_model_len: 4096

backend:
  name: sglang

workload:
  type: fixed_prompt
  num_requests: 100
  concurrency: 1
  prompt: "Explain how LLM inference works."
  output_length: 256

optimizations:
  prefix_caching:
    enabled: false
  speculative_decoding:
    enabled: false
  quantization:
    enabled: false
  parallelism:
    tensor_parallel_size: 1
    pipeline_parallel_size: 1

benchmark:
  warmup_requests: 5
  repetitions: 3
```

Run the experiment:

```bash
python -m inference_lab.run_experiment \
    --config configs/sglang/baseline.yaml
```

### Speculative decoding experiments

The SGLang speculative decoding configurations demonstrate three different setups.

**Baseline**

```yaml
speculative_decoding:
  enabled: false
```

**Draft model**

```yaml
speculative_decoding:
  enabled: true
  method: draft_model
  draft_model: Qwen/Qwen3-0.6B
  num_speculative_tokens: 5
```

**N-gram**

```yaml
speculative_decoding:
  enabled: true
  method: ngram
  num_speculative_tokens: 5
  prompt_lookup_min: 2
  prompt_lookup_max: 5
```

Run the three experiments:

```bash
python -m inference_lab.run_experiment \
    --config configs/sglang/speculative-decoding-baseline.yaml

python -m inference_lab.run_experiment \
    --config configs/sglang/speculative-decoding-draft-model.yaml

python -m inference_lab.run_experiment \
    --config configs/sglang/speculative-decoding-ngram.yaml
```

### Shared-prefix workload

The `shared_prefix` workload generates requests with a common prefix and different suffixes.

This is useful for evaluating prefix caching because multiple requests can reuse the same prefix.

Example:

```yaml
workload:
  type: shared_prefix
  num_requests: 10
  concurrency: 1
  shared_prefix: "Explain the following concepts in machine learning:"
  unique_suffixes:
    - " supervised learning"
    - " unsupervised learning"
    - " reinforcement learning"
    - " transfer learning"
    - " few-shot learning"
    - " model distillation"
    - " quantization"
    - " speculative decoding"
    - " attention mechanisms"
    - " transformer architectures"
  output_length: 128
```

For meaningful comparisons, use the same workload and model settings when enabling and disabling prefix caching.

## Comparing experiments

Experiment results are persisted as JSON and can be compared using the comparison script.

```bash
python scripts/compare_experiments.py
```

The comparison workflow is intended to help evaluate changes in metrics such as:

- Generation time
- Output tokens per second
- Prompt and completion token counts
- Repetition-level performance variation

Use multiple repetitions and compare median throughput as well as the mean, particularly when inference runs have high variance.

## Development and testing

Run the unit tests:

```bash
pytest tests/unit -v
```

Run the full test suite:

```bash
pytest
```

Run linting:

```bash
ruff check .
```

## Project goals

The longer-term goal is to build a framework for implementing and evaluating inference optimisations independently of existing inference engines.

Planned areas of exploration include:

- Custom KV cache implementations
- Alternative prefix caching strategies
- Speculative decoding algorithms
- Quantization methods
- Tensor and pipeline parallelism
- Disaggregated prefill and decode
- More detailed latency and KV cache metrics

The framework aims to make it possible to compare custom implementations against optimisations provided by production inference engines.

## References

- [vLLM documentation](https://docs.vllm.ai/)
- [SGLang documentation](https://docs.sglang.ai/)
- [SGLang GitHub repository](https://github.com/sgl-project/sglang)
