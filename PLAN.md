# Inference Optimization Lab --- Project Plan

## 1. Project overview

Build a modular framework for configuring, running, and comparing LLM
inference optimizations. The framework will support multiple execution
backends and a common experiment workflow so that optimizations can be
evaluated individually and in compatible combinations.

### Initial optimization areas

1.  **Caching:** prefix caching and KV-cache reuse.
2.  **Decoding:** speculative decoding and adaptive speculation.
3.  **Quantization:** BF16/FP16 baselines, INT8, and INT4 methods.
4.  **Parallelism:** tensor, pipeline, and data parallelism.
5.  **Serving architecture:** prefill/decode disaggregation.

### Core principles

-   Keep experiment configuration separate from implementation.
-   Use common backend and metrics interfaces where appropriate.
-   Record enough metadata to reproduce every experiment.
-   Compare optimizations against a controlled baseline.
-   Distinguish correctness, quality, and performance evaluation.
-   Treat unsupported combinations explicitly rather than silently
    running invalid experiments.
-   Start with a single-GPU setup; design for distributed execution, but
    defer it until later.

------------------------------------------------------------------------

## 2. High-level architecture

The framework is organised into these layers:

  -----------------------------------------------------------------------
  Layer                               Responsibility
  ----------------------------------- -----------------------------------
  Configuration                       Parse, validate, and represent
                                      experiment settings

  Model registry                      Identify model, tokenizer, and
                                      model-specific settings

  Workload generator                  Produce controlled prompts and
                                      request-arrival patterns

  Optimization plugins                Describe and configure optimization
                                      techniques

  Execution backends                  Run inference through vLLM, custom
                                      PyTorch, or later SGLang

  Metrics collection                  Capture latency, throughput,
                                      memory, quality, and cost metrics

  Experiment runner                   Coordinate setup, execution,
                                      teardown, and error handling

  Result storage/reporting            Persist configurations and results;
                                      compare experiments
  -----------------------------------------------------------------------

### Suggested repository layout

``` text
inference-optimization-lab/
├── PLAN.md
├── pyproject.toml
├── README.md
├── .gitignore
├── configs/
│   ├── models/
│   ├── workloads/
│   └── experiments/
├── src/
│   └── inference_lab/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── experiment.py
│       │   └── registry.py
│       ├── backends/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── vllm.py
│       │   └── pytorch.py
│       ├── optimizations/
│       │   ├── caching/
│       │   ├── speculative/
│       │   ├── quantization/
│       │   ├── parallelism/
│       │   └── disaggregation/
│       ├── workloads/
│       ├── metrics/
│       ├── benchmarks/
│       └── reporting/
├── tests/
│   ├── unit/
│   └── integration/
├── experiments/
└── results/
```

The directories can be introduced incrementally. Avoid creating empty
abstractions for every future feature before there is a concrete use for
them.

------------------------------------------------------------------------

## 3. Phase 0 --- Development environment and project scaffold

### Step 0.1: Create the repository

-   [ ] Create the `inference-optimization-lab` repository.
-   [ ] Create the directory structure shown above, starting with only
    the directories needed for the first milestone.
-   [ ] Add a `.gitignore` for virtual environments, Python caches,
    local environment files, logs, and generated results.

### Step 0.2: Create and activate a virtual environment

Run from the repository root:

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

-   [ ] Verify that `which python` points to `.venv/bin/python`.
-   [ ] Keep the virtual environment out of version control.

### Step 0.3: Establish package metadata and dependencies

-   [ ] Create `pyproject.toml`.
-   [ ] Configure the package so it can be installed in editable mode
    with `pip install -e .`.
-   [ ] Add lightweight development dependencies first: PyYAML,
    Pydantic, pytest, Matplotlib, and pandas.
-   [ ] Pin or constrain dependency versions once the first working
    environment is established.
-   [ ] Do not install GPU-specific dependencies on the Intel Mac
    development machine unless they are needed for a specific task.

**Deliverable:** A clean Python project that imports correctly and has a
repeatable development environment.

------------------------------------------------------------------------

## 4. Phase 1 --- Configuration and core abstractions

### Step 1.1: Define the experiment configuration schema

Create typed configuration models for:

-   [ ] Model configuration: model identifier, dtype, maximum context
    length, and model-specific options.
-   [ ] Backend configuration: backend name and backend-specific
    settings.
-   [ ] Workload configuration: request count, concurrency, input
    length, output length, and workload type.
-   [ ] Optimization configuration: enabled techniques and their
    parameters.
-   [ ] Benchmark configuration: warm-up count, repetitions, random
    seed, and measurement settings.
-   [ ] Output configuration: result location and experiment name.

Use Pydantic for validation. YAML should be the human-editable
representation; validated Python objects should be passed to the rest of
the framework.

### Step 1.2: Define configuration validation

-   [ ] Reject unknown or invalid values where appropriate.
-   [ ] Check required settings for enabled optimizations.
-   [ ] Validate numeric ranges and mutually exclusive settings.
-   [ ] Separate generic settings from backend-specific settings.
-   [ ] Produce clear error messages that identify the invalid
    configuration path.

### Step 1.3: Create example YAML configurations

Create an initial baseline experiment, for example:

``` yaml
experiment:
  name: qwen3-4b-baseline
  seed: 42

model:
  name: Qwen/Qwen3-4B
  dtype: bfloat16
  max_model_len: 4096

backend:
  name: vllm

workload:
  type: fixed_length
  num_requests: 100
  concurrency: 1
  input_length: 1024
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

benchmark:
  warmup_requests: 5
  repetitions: 3
```

The exact supported fields should evolve with the implementation. Do not
imply that every option is supported just because it appears in an
example.

### Step 1.4: Define the backend abstraction

Create `src/inference_lab/backends/base.py`.

-   [ ] Define an abstract `InferenceBackend` interface.
-   [ ] Specify how a backend is initialised.
-   [ ] Specify how requests are submitted and results returned.
-   [ ] Specify how metrics are exposed.
-   [ ] Specify how resources are released.
-   [ ] Define common request and response data structures so
    backend-specific response objects do not leak into the core
    framework.

Keep lifecycle and execution semantics clear. A synchronous interface is
sufficient for the first implementation; revisit asynchronous execution
when concurrent serving workloads require it.

### Step 1.5: Add unit tests

-   [ ] Test valid YAML parsing.
-   [ ] Test missing required fields.
-   [ ] Test invalid values and incompatible settings.
-   [ ] Test conversion from YAML into typed configuration objects.
-   [ ] Test that the abstract backend cannot be instantiated directly.

**Deliverable:** A validated experiment configuration and a stable
backend contract, without requiring a GPU.

------------------------------------------------------------------------

## 5. Phase 2 --- Baseline inference backend

### Step 2.1: Prepare cloud GPU execution

-   [ ] Select a cloud NVIDIA GPU instance appropriate for the model and
    budget.
-   [ ] Record GPU model, VRAM, driver, CUDA, Python, and package
    versions.
-   [ ] Install and verify a compatible vLLM environment.
-   [ ] Keep cloud setup instructions in the project documentation.
-   [ ] Ensure experiments can be run remotely while code and
    configuration remain version-controlled.

Start with a single GPU. The Qwen3-4B target model is the initial
benchmark model; confirm that the selected GPU has enough memory for the
model, runtime overhead, and KV cache.

### Step 2.2: Implement `VLLMBackend`

Create `src/inference_lab/backends/vllm.py`.

-   [ ] Implement backend initialisation from validated configuration.
-   [ ] Load the configured model and tokenizer through the selected
    vLLM interface.
-   [ ] Implement request submission and response normalisation.
-   [ ] Expose backend metrics where available.
-   [ ] Implement reliable shutdown and resource cleanup.
-   [ ] Handle startup and generation errors without leaving resources
    running.

### Step 2.3: Implement a simple baseline command

Support a command such as:

``` bash
python -m inference_lab run \
    --config configs/experiments/baseline.yaml
```

-   [ ] Load and validate configuration.
-   [ ] Create the selected backend.
-   [ ] Run a small smoke-test workload.
-   [ ] Collect results.
-   [ ] Save the experiment record.

### Step 2.4: Verify baseline correctness

-   [ ] Confirm that generated outputs are non-empty and valid.
-   [ ] Confirm that request counts and output lengths are handled as
    expected.
-   [ ] Check that repeated runs with the same settings are comparable.
-   [ ] Record model and runtime versions with each run.

**Deliverable:** A working single-GPU baseline that can be invoked from
a YAML configuration.

------------------------------------------------------------------------

## 6. Phase 3 --- Workloads, metrics, and experiment tracking

### Step 3.1: Implement workload generation

Support controlled workloads before introducing optimizations.

-   [ ] Fixed input and output lengths.
-   [ ] Short-prompt / short-generation workloads.
-   [ ] Long-prompt / short-generation workloads to stress prefill.
-   [ ] Short-prompt / long-generation workloads to stress decode.
-   [ ] Repeated shared prefixes for prefix-cache experiments.
-   [ ] Configurable concurrency and request arrival patterns.
-   [ ] Fixed random seeds and saved workload definitions.

For meaningful comparisons, use the same prompts, request order, arrival
pattern, and generation settings for the baseline and optimized runs.

### Step 3.2: Implement common metrics

Collect, where available:

**Latency** - \[ \] Time to first token (TTFT). - \[ \] Inter-token
latency (ITL). - \[ \] Time per output token (TPOT), with its definition
documented. - \[ \] End-to-end request latency. - \[ \] Median and tail
percentiles, such as P90, P95, and P99.

**Throughput** - \[ \] Output tokens per second. - \[ \] Input tokens
per second. - \[ \] Requests per second. - \[ \] Aggregate throughput
and per-request latency separately.

**Resources** - \[ \] Peak GPU memory. - \[ \] GPU utilisation. - \[ \]
KV cache utilisation, when exposed by the backend. - \[ \] CPU and
host-memory usage where useful.

**Quality and efficiency** - \[ \] Task-specific accuracy or quality
score. - \[ \] Output consistency or distributional checks where
required. - \[ \] Cost per request or per generated token when resource
pricing is available.

Document metric definitions and units. Do not compare metrics from
different backends unless their definitions and measurement boundaries
match.

### Step 3.3: Add warm-up and repeated measurements

-   [ ] Run warm-up requests outside the measured interval.
-   [ ] Repeat each experiment enough times to assess variability.
-   [ ] Record raw request-level measurements where practical.
-   [ ] Report summary statistics rather than only a single average.
-   [ ] Separate cold-cache and warm-cache measurements.
-   [ ] Record failures, timeouts, and incomplete runs.

### Step 3.4: Persist experiment results

Use SQLite initially.

Each experiment record should include:

-   [ ] Experiment identifier and timestamp.
-   [ ] Full validated configuration.
-   [ ] Model identifier and revision, where available.
-   [ ] Backend and dependency versions.
-   [ ] Hardware and runtime metadata.
-   [ ] Workload definition and random seed.
-   [ ] Raw or aggregated metrics.
-   [ ] Run status and error details.

**Deliverable:** Reproducible baseline benchmarks with structured
results and basic comparison reports.

------------------------------------------------------------------------

## 7. Phase 4 --- Optimization plugins

Implement optimizations incrementally. Each plugin should document its
configuration, backend support, constraints, correctness checks, and
relevant metrics.

### Step 4.1: Prefix caching

-   [ ] Enable and disable prefix caching through configuration.
-   [ ] Create workloads with shared and non-shared prefixes.
-   [ ] Compare cold-cache and warm-cache runs.
-   [ ] Measure cache hit rate, TTFT, throughput, and memory
    utilisation.
-   [ ] Investigate cache capacity and eviction behaviour where
    configurable.
-   [ ] Verify that cached and uncached execution produce equivalent
    outputs under the same generation settings.

**Deliverable:** A controlled prefix-caching benchmark.

### Step 4.2: Quantization

-   [ ] Establish BF16 or FP16 as the initial reference precision,
    depending on hardware support.
-   [ ] Add supported quantized model formats and methods, starting with
    one practical method.
-   [ ] Record the exact quantization method, checkpoint, and
    calibration details.
-   [ ] Measure model memory, peak GPU memory, latency, and throughput.
-   [ ] Evaluate quality against the reference model using a fixed
    evaluation set.
-   [ ] Distinguish weight-only from weight-and-activation quantization.

Do not assume INT4 or INT8 is automatically faster. Results depend on
hardware, kernels, model shape, and serving engine.

**Deliverable:** Quality, memory, and performance comparisons across
supported precisions.

### Step 4.3: Speculative decoding

-   [ ] Add a compatible draft model configuration.
-   [ ] First implement a correctness-focused custom speculative
    decoding prototype in PyTorch or a dedicated experimental backend.
-   [ ] Implement draft generation and target verification.
-   [ ] Implement the appropriate acceptance and rejection procedure.
-   [ ] Test greedy equivalence and stochastic distributional
    correctness as applicable.
-   [ ] Measure acceptance rate, draft length, target calls, latency,
    and throughput.
-   [ ] Compare fixed draft lengths.
-   [ ] Implement and evaluate adaptive draft length.
-   [ ] Compare custom results with a supported serving-engine
    implementation where practical.

**Deliverable:** A tested speculative decoding implementation and
benchmark study.

### Step 4.4: Tensor and pipeline parallelism

-   [ ] Add tensor-parallel configuration.
-   [ ] Verify model partitioning and execution across multiple GPUs.
-   [ ] Measure single-GPU and multi-GPU latency and throughput.
-   [ ] Record communication overhead and GPU utilisation.
-   [ ] Calculate scaling efficiency.
-   [ ] Investigate pipeline parallelism separately, including pipeline
    bubbles and stage imbalance.
-   [ ] Document model and hardware configurations that support each
    mode.

**Deliverable:** Multi-GPU scaling experiments.

### Step 4.5: Prefill/decode disaggregation

-   [ ] Define separate prefill and decode worker roles.
-   [ ] Set up a supported serving implementation or prototype.
-   [ ] Implement or configure KV transfer between workers.
-   [ ] Measure TTFT, TPOT, throughput, GPU utilisation, and transfer
    overhead.
-   [ ] Compare disaggregated and colocated execution under several
    workload mixes.
-   [ ] Investigate scheduling and resource allocation.

**Deliverable:** A distributed serving experiment comparing colocated
and disaggregated execution.

------------------------------------------------------------------------

## 8. Phase 5 --- Optimization compatibility and combined experiments

### Step 5.1: Define compatibility metadata

For every optimization, record:

-   [ ] Supported backends.
-   [ ] Required hardware.
-   [ ] Required model or checkpoint properties.
-   [ ] Dependencies on other optimizations.
-   [ ] Known incompatibilities.
-   [ ] Configuration constraints.

### Step 5.2: Validate combinations

-   [ ] Reject combinations known to be unsupported.
-   [ ] Warn about combinations with unverified behaviour.
-   [ ] Record the actual runtime configuration used by the backend.
-   [ ] Do not silently ignore an optimization requested by the user.

### Step 5.3: Run combined experiments

Start with a small number of meaningful combinations, for example:

-   [ ] Prefix caching + quantization.
-   [ ] Speculative decoding + quantization.
-   [ ] Tensor parallelism + quantization.
-   [ ] Disaggregation + tensor parallelism, once distributed
    infrastructure is available.

Compare each combination against both the baseline and the individual
optimizations. This reveals whether benefits are additive, redundant, or
conflicting.

**Deliverable:** A compatibility-aware experiment system and a small set
of combined optimization studies.

------------------------------------------------------------------------

## 9. Phase 6 --- Analysis, reporting, and documentation

### Step 6.1: Comparison reports

-   [ ] Compare runs using identical workload definitions.
-   [ ] Plot latency distributions and throughput.
-   [ ] Plot memory usage and quality metrics.
-   [ ] Calculate speedup and memory reduction relative to baseline.
-   [ ] Include uncertainty or run-to-run variation.
-   [ ] Identify regressions as well as improvements.

### Step 6.2: Reproducibility

-   [ ] Save configuration snapshots with results.
-   [ ] Record source-code commit and dependency versions.
-   [ ] Record hardware and runtime details.
-   [ ] Document known measurement limitations.
-   [ ] Provide commands to reproduce representative experiments.

### Step 6.3: Project documentation

-   [ ] Explain architecture and component boundaries.
-   [ ] Document installation and cloud setup.
-   [ ] Provide example YAML configurations.
-   [ ] Explain supported optimizations and backend limitations.
-   [ ] Include benchmark methodology and metric definitions.
-   [ ] Publish results with honest discussion of limitations.

**Deliverable:** A documented, reproducible project suitable for a
technical portfolio.

------------------------------------------------------------------------

## 10. Recommended implementation order

The following is the practical order of work. Later phases should not
block completion of the core framework.

    Order Task                                     Priority
  ------- ---------------------------------------- ----------
        1 Repository, venv, and package scaffold   Required
        2 Configuration schema and validation      Required
        3 Backend abstraction                      Required
        4 Single-GPU vLLM backend                  Required
        5 Baseline workload runner                 Required
        6 Metrics and result storage               Required
        7 Prefix caching                           High
        8 Quantization                             High
        9 Speculative decoding                     High
       10 Combined optimization experiments        High
       11 Tensor parallelism                       Later
       12 Pipeline parallelism                     Later
       13 Prefill/decode disaggregation            Later
       14 Advanced reporting and documentation     Ongoing

------------------------------------------------------------------------

## 11. Definition of done

The project is successful when a user can:

1.  Select a model, backend, workload, and optimization settings through
    YAML.
2.  Run an experiment through a consistent command-line interface.
3.  Have unsupported configurations rejected with useful explanations.
4.  Execute baseline and optimized workloads under controlled
    conditions.
5.  Compare latency, throughput, memory, and quality.
6.  Inspect the configuration and environment associated with each
    result.
7.  Reproduce representative experiments.
8.  Combine supported optimizations and evaluate their interactions.

The framework should make it easy to add another optimization without
rewriting the experiment runner, workload generator, or reporting
system.

## 12. Immediate next actions

Start with these tasks, in order:

-   [ ] Create the initial repository structure.
-   [ ] Add `pyproject.toml` and install the project in editable mode.
-   [ ] Implement typed configuration models in
    `src/inference_lab/core/config.py`.
-   [ ] Add the baseline YAML configuration.
-   [ ] Implement `InferenceBackend` in
    `src/inference_lab/backends/base.py`.
-   [ ] Write unit tests for configuration parsing and backend
    abstraction.

**Do not start implementing optimization algorithms yet.** First
establish a reliable configuration, execution, and measurement path.
Every subsequent optimization will depend on it.
