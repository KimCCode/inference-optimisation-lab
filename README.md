# Inference Optimization Lab

A configurable framework for benchmarking Large Language Model (LLM) inference optimizations using backends such as vLLM.

The goal of this project is to provide a modular environment for evaluating inference optimizations under consistent workloads and benchmark configurations. Experiments can be defined using YAML, executed with different backend configurations, and compared using collected performance metrics.

## Project Structure

```text
src/
└── inference_lab/
    ├── backends/
    │   ├── __init__.py
    │   ├── base.py              # Abstract interface shared by all inference backends
    │   ├── factory.py           # Creates the configured inference backend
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

## Features

### Configurable experiments

Experiments are defined using YAML configuration files. Configuration models validate experiment settings before execution.

A configuration defines:

- Experiment name and metadata.
- Model and inference settings.
- Backend selection and backend-specific options.
- Workload type and parameters.
- Benchmark settings, including warm-up requests and repetitions.
- Inference optimizations.

This makes it possible to run different experiments without changing the benchmark implementation.

### Modular backend architecture

The framework uses a common abstract backend interface so that experiment execution is not tied directly to a particular inference engine.

The current implementation includes:

- **vLLM backend:** Runs inference using the vLLM offline `LLM.generate()` API.
- **Backend factory:** Selects the backend based on the experiment configuration.

The shared interface provides methods for starting the backend, generating responses, collecting metrics, and shutting down.

### Workload generation

Workloads are generated independently of the inference backend.

Currently supported workloads include:

- **Fixed prompt:** Generates requests using a fixed prompt and configured output length.
- **Shared prefix:** Generates requests with a common prompt prefix and different suffixes. This is useful for evaluating prefix caching.

Workload generation is designed to be extensible so that additional workload patterns can be introduced later.

### Inference optimizations

The framework currently supports configuring and evaluating the following optimizations:

- **Prefix caching:** Enables vLLM's prefix caching to reuse cached KV blocks when requests share prompt prefixes.
- **Speculative decoding:** Configures a draft model to propose tokens that the target model can verify, potentially reducing generation time.
- **Quantisation:** Supports configuring quantisation through the inference backend to evaluate lower-precision model execution.

Optimizations are configured independently so that their impact can be measured against a baseline experiment.

### Benchmark execution

The experiment runner handles the benchmark lifecycle:

1. Loads the experiment configuration.
2. Collects environment information.
3. Starts the selected backend.
4. Generates workload requests.
5. Executes warm-up requests.
6. Runs the configured number of measured repetitions.
7. Collects and aggregates metrics.
8. Saves experiment results.

Warm-up requests are excluded from measured repetitions to reduce the impact of initialisation overhead.

### Metrics

The current benchmark collects batch-level inference metrics, including:

- Request count.
- Prompt tokens.
- Completion tokens.
- Generation time.
- Output tokens per second.

Metrics are collected for individual repetitions and aggregated across the experiment.

### Environment metadata

The environment collector records information useful for reproducibility, including:

- Hardware information.
- Python version.
- CUDA information.
- Relevant package versions.

This information is saved alongside experiment results to help identify differences between benchmark environments.

### Result storage

Experiment results are persisted as JSON files.

Each experiment receives a unique ID and has its own result directory. The storage implementation records experiment metadata, configuration, environment information, aggregate metrics, and individual repetition results.

Results are saved after each measured repetition, allowing partial results to be retained if an experiment fails.

### Experiment comparison

The comparison script compares a baseline experiment against a candidate experiment.

It displays:

- Mean metrics for both experiments.
- Standard deviation across repetitions.
- Percentage change relative to the baseline.
- Warnings when important configuration or environment settings differ.

The baseline is always the first argument and the candidate is the second.

Positive percentage changes indicate that a metric increased. Whether this is an improvement depends on the metric. For example, increased output tokens per second is generally desirable, while increased generation time is generally undesirable.

## Project Setup

### Local development (macOS)

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
pip install -e ".[dev]"
```

**Note:** vLLM GPU inference is not supported in this local macOS environment. Use mocked backends for local testing.

### RunPod GPU environment

Install UV:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Create and activate a Python 3.12 virtual environment:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Install vLLM first, allowing UV to select the appropriate PyTorch backend:

```bash
uv pip install vllm --torch-backend=auto
```

Install the project and development dependencies:

```bash
uv pip install -e ".[dev]"
```

## Running Tests

Run the complete test suite:

```bash
pytest
```

Run only unit tests:

```bash
pytest tests/unit -v
```

Run only integration tests:

```bash
pytest tests/integration -v
```

Run a specific test file:

```bash
pytest tests/unit/backends/test_vllm.py -v
```

Run tests matching a particular name:

```bash
pytest -k prefix_caching -v
```

## Running Experiments

Experiments are configured using YAML files in `configs/experiments/`.

### Run the baseline experiment

```bash
python -m inference_lab.run_experiment \
    --config configs/experiments/baseline.yaml
```

### Run the prefix-caching experiment

```bash
python -m inference_lab.run_experiment \
    --config configs/experiments/prefix_caching.yaml
```

### Run the speculative-decoding experiment

```bash
python -m inference_lab.run_experiment \
    --config configs/experiments/speculative_decoding.yaml
```

### Create a new experiment configuration

Copy an existing configuration:

```bash
cp configs/experiments/baseline.yaml \
    configs/experiments/my_experiment.yaml
```

Modify the experiment name, workload, and optimisation settings in the new YAML file.

For example, to enable prefix caching:

```yaml
experiment:
  name: prefix-caching

optimizations:
  prefix_caching:
    enabled: true
```

Other optimizations, such as speculative decoding and quantisation, can be configured through their corresponding sections in the experiment configuration.

Keep other settings unchanged when comparing a single optimization against the baseline. This helps isolate the impact of the optimization being evaluated.

## Comparing Experiments

Use the comparison script to compare two experiment result directories:

```bash
python scripts/compare_experiments.py \
    results/<baseline-experiment-id> \
    results/<candidate-experiment-id>
```

The first argument is always the baseline. The second argument is the candidate.

The script displays the mean and standard deviation for comparable metrics, along with the percentage change relative to the baseline.

It also warns when important configuration or environment settings differ, since these differences can affect the validity of the comparison.

### Finding an experiment ID

Use the helper script to find an experiment ID from its experiment name:

```bash
python scripts/get_experiment_id.py <experiment-name>
```

Use the returned ID when running the comparison script.

## Results

Each experiment is assigned a unique ID.

Results are stored in the following structure:

```text
results/
└── <experiment-id>/
    ├── experiment.json
    └── repetitions/
        ├── repetition_1.json
        ├── repetition_2.json
        └── repetition_3.json
```

### experiment.json

Contains:

- Experiment metadata and status.
- Experiment configuration.
- Hardware and software environment.
- Aggregated metrics.
- Execution duration.
- Error information, if applicable.

### repetitions/

Contains individual metrics for each measured repetition.

Results are saved after each repetition, allowing partial results to be retained if an experiment fails.

## Hardware Requirements

The current vLLM backend requires a supported Linux environment with an NVIDIA GPU.

Local development and unit testing can be performed on macOS using mocked backends.

Actual GPU inference experiments should be run in a suitable GPU environment, such as RunPod.

## Current Benchmark Scope

The current implementation focuses on offline inference benchmarking and supports:

- Configurable experiment definitions using YAML.
- Modular inference backend architecture.
- vLLM offline inference.
- Fixed-prompt and shared-prefix workloads.
- Prefix caching.
- Speculative decoding.
- Quantisation configuration.
- Warm-up requests and repeated measurements.
- Batch-level inference metrics and aggregation.
- Hardware and software environment metadata.
- JSON experiment result storage.
- Experiment comparison and experiment ID lookup.

The framework is designed to make it straightforward to add further inference backends, workloads, optimizations, and metrics.