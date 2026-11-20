# Inference Optimization Lab

A configurable framework for benchmarking LLM inference optimizations using backends such as vLLM.

## Project Structure

```text
inference-optimization-lab/
│
├── configs/
│   └── experiments/
│       ├── baseline.yaml                  # Defines the baseline experiment configuration.
│       └── prefix_caching.yaml            # Defines an experiment with prefix caching enabled.
│
├── results/
│   └── <experiment-id>/
│       ├── experiment.json                # Stores experiment metadata, configuration, environment and aggregate metrics.
│       └── repetitions/                   # Stores metrics for each individual repetition.
│
├── scripts/
│   └── compare_experiments.py             # Compares two experiments and displays their metrics and percentage changes.
│
├── src/
│   └── inference_lab/
│       ├── __init__.py                    # Marks inference_lab as a Python package.
│       ├── run_experiment.py              # Provides the CLI entry point for loading and running experiments.
│       │
│       ├── backends/
│       │   ├── __init__.py                # Marks the backends module as a Python package.
│       │   ├── base.py                    # Defines the abstract interface for inference backends.
│       │   └── vllm.py                    # Implements inference using the vLLM engine.
│       │
│       ├── core/
│       │   ├── __init__.py                # Marks the core module as a Python package.
│       │   ├── config.py                  # Defines and validates experiment configuration models.
│       │   ├── experiment.py              # Implements experiment execution, warm-ups, repetitions and metric aggregation.
│       │   └── types.py                   # Defines shared data structures for requests, responses and experiment results.
│       │
│       ├── environment/
│       │   ├── __init__.py                # Exposes the environment collector.
│       │   └── collector.py               # Collects hardware, Python, CUDA and package version information.
│       │
│       ├── metrics/
│       │   └── collector.py               # Calculates batch-level inference metrics such as throughput and generation time.
│       │
│       ├── storage/
│       │   ├── base.py                    # Defines the abstract interface for result storage implementations.
│       │   └── json_storage.py            # Persists experiment results and metadata as JSON files.
│       │
│       └── workloads/
│           ├── base.py                    # Defines the protocol for workload generators.
│           └── fixed_prompt.py            # Generates requests using a fixed prompt and output length.
│
├── tests/
│   ├── unit/
│   │   ├── backends/
│   │   │   └── test_vllm.py               # Tests vLLM backend behaviour using mocked components.
│   │   ├── environment/
│   │   │   └── test_collector.py          # Tests environment metadata collection.
│   │   └── storage/
│   │       └── test_json_storage.py       # Tests JSON result storage operations.
│   │
│   └── integration/
│       └── test_experiment_storage.py     # Tests experiment execution and storage working together.
│
├── .gitignore                             # Specifies files and directories excluded from Git.
├── DESIGN.md                              # Documents architectural decisions and implementation assumptions.
├── PLAN.md                                # Outlines development phases and implementation milestones.
├── README.md                              # Documents the project, setup and commonly used commands.
└── pyproject.toml                         # Defines project metadata, dependencies and development tooling.
```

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

Note: vLLM GPU inference is not supported in this local macOS environment. Use mocked backends for local testing.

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

Install vLLM first, allowing `uv` to select the appropriate PyTorch backend:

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

### Create a new experiment configuration

Copy an existing configuration:

```bash
cp configs/experiments/baseline.yaml \
   configs/experiments/my_experiment.yaml
```

Modify the experiment name and optimisation settings in the new YAML file.

For example, to enable prefix caching:

```yaml
experiment:
  name: prefix-caching

optimizations:
  prefix_caching:
    enabled: true
```

Keep other settings unchanged when comparing a single optimisation against the baseline.

## Comparing Experiments

Use the comparison script to compare two experiment result directories:

```bash
python scripts/compare_experiments.py \
    results/<baseline-experiment-id> \
    results/<candidate-experiment-id>
```

The first argument is always the baseline. The second argument is the candidate.

The script displays:

- Mean metrics for both experiments.
- Standard deviation across repetitions.
- Percentage change relative to the baseline.
- Warnings when important configuration or environment settings differ.

Positive percentage changes indicate that a metric increased. Whether this is an improvement depends on the metric.

For example, increased output tokens per second is generally desirable, while increased generation time is generally undesirable.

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

Local development and unit testing can be performed on macOS using a mocked vLLM backend.

Actual GPU inference experiments should be run in a suitable GPU environment, such as RunPod.

## Current Benchmark Scope

The current implementation supports:

- Configurable experiment definitions.
- Fixed-prompt workloads.
- vLLM offline inference.
- Prefix-caching configuration.
- Warm-up requests and repeated measurements.
- Aggregate throughput and token metrics.
- JSON result storage.
- Environment metadata collection.
- Experiment comparison.