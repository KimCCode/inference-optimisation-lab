# Design Decisions

This document records the design decisions for the Inference Optimization Lab. It describes the responsibilities of individual files, the reasoning behind their design, and important implementation constraints.

The project aims to provide a modular framework for configuring, combining, and benchmarking LLM inference optimisations.

---

## `pyproject.toml`

- Use `setuptools` as the build backend.
- Use a `src/` layout to separate application source code from tests and project configuration.
- Require Python 3.10 or newer.
- Use Pydantic v2 for configuration validation.
- Use PyYAML for YAML configuration loading.
- Keep development dependencies separate from runtime dependencies.
- Use pytest for testing and Ruff for linting.
- Keep vLLM as an optional runtime dependency rather than a mandatory dependency. This allows the framework's core functionality and unit tests to work without installing vLLM.

## `src/inference_lab/__init__.py`

- Keep the package initialiser empty initially.
- Only add public API exports when there is a clear need for them.
- Avoid unnecessary imports and side effects during package initialisation.

## `src/inference_lab/core/__init__.py`

- Keep the package initialiser empty initially.
- Core modules should be imported explicitly by consumers.

## `src/inference_lab/core/config.py`

- Use Pydantic models to represent and validate experiment configurations.
- Use YAML as the human-readable configuration format.
- Separate configuration into logical sections, including:
  - Experiment metadata.
  - Model configuration.
  - Workload configuration.
  - Optimisation configuration.
  - Backend configuration.
- Configuration should describe what an experiment should run, not implement how it runs.
- Keep model, workload, backend, and optimisation settings separate to avoid coupling unrelated concerns.
- Validate invalid configuration values before starting an experiment.
- Allow backend-specific options through a dedicated options field.
- Avoid putting backend-specific implementation details directly into the common configuration interface unless they are genuinely shared.

## `src/inference_lab/core/types.py`

- Define common data structures shared across the framework.
- Use dataclasses for simple data-transfer objects.
- Keep backend-specific request and response objects out of the core framework.
- Define `GenerationRequest` as the standard input to every backend.
- Define `GenerationResponse` as the normalised output from every backend.
- Include a request ID so responses can be associated with their original requests.
- Include generation parameters such as maximum new tokens, temperature, top-p, and seed.
- Define `ExperimentResult` as the common result returned by an experiment run.
- Keep the common types independent of vLLM, PyTorch, and other inference engines.

## `src/inference_lab/core/experiment.py`

- Implement an `ExperimentRunner` responsible for executing a single experiment.
- Accept an `ExperimentConfig`, an `InferenceBackend`, and a list of `GenerationRequest` objects.
- Keep backend selection separate from experiment execution.
- The runner should:
  1. Start the backend.
  2. Generate responses.
  3. Collect backend metrics.
  4. Shut down the backend.
  5. Return an `ExperimentResult`.
- Use `try/finally` to ensure the backend is shut down if generation or metric collection fails.
- Measure total experiment duration using `time.perf_counter()`.
- Keep workload generation, result persistence, and command-line interfaces outside the runner.
- Backend startup failures should be handled by the backend itself if partial initialisation requires cleanup.

## `src/inference_lab/core/registry.py`

- Reserve this module for registering and retrieving backends and optimisation implementations.
- Keep registration separate from experiment execution.
- Introduce registry functionality when multiple implementations need to be selected dynamically.
- Avoid introducing unnecessary abstraction before there are multiple concrete implementations.

## `src/inference_lab/backends/__init__.py`

- Keep the package initialiser empty initially.
- Backend implementations should be imported explicitly.

## `src/inference_lab/backends/base.py`

- Define `InferenceBackend` as an abstract base class.
- Require all backends to implement:
  - `start(config)`: initialise the inference engine.
  - `generate(requests)`: generate responses for a batch of requests.
  - `get_metrics()`: return metrics collected during inference.
  - `shutdown()`: release backend resources.
- Use the common `ExperimentConfig`, `GenerationRequest`, and `GenerationResponse` types.
- Ensure every backend exposes the same interface.
- Keep implementation-specific behaviour inside concrete backend classes.

## `src/inference_lab/backends/vllm.py`

- Implement a backend using vLLM's offline Python API.
- Use vLLM to benchmark optimisations through an established inference engine rather than reimplementing all inference optimisations ourselves.
- Import vLLM lazily inside `start()` so the core framework can operate without vLLM installed.
- Configure the engine using the model and parallelism settings from the experiment configuration.
- Allow additional vLLM-specific settings through `backend.options`.
- Prevent backend options from overriding core engine settings.
- Convert common `GenerationRequest` objects into vLLM sampling parameters.
- Convert vLLM outputs into common `GenerationResponse` objects.
- Collect basic metrics, including:
  - Request count.
  - Generation duration.
  - Prompt token count.
  - Completion token count.
  - Output tokens per second.
- Return a copy of the metrics dictionary to prevent callers from modifying internal state.
- Reject generation requests when the backend has not been started.
- Reject attempts to start an already-running backend.
- Use the offline `LLM.generate()` interface for initial experiments.

**Known limitations:**

- The initial implementation does not yet translate all optimisation configuration fields into vLLM engine settings.
- Prefix caching, quantisation, and speculative decoding require explicit feature-specific configuration support.
- Current metrics represent the most recent generation batch rather than a complete experiment history.
- Offline generation does not simulate realistic online request arrival patterns or serving concurrency.
- vLLM API compatibility must be checked against the version installed in the execution environment.
- Resource cleanup currently relies on releasing references to the engine and its associated Python objects.

## `src/inference_lab/backends/pytorch.py`

- Reserve this backend for inference algorithms implemented directly using PyTorch.
- Use it when direct control over model execution is necessary.
- Prioritise algorithmic experimentation over production-grade inference performance.
- Use it to investigate techniques such as speculative decoding, draft-and-verify execution, and KV-cache manipulation.
- Keep the same common backend interface as the vLLM implementation.

## `src/inference_lab/workloads/fixed_length.py`

- Implement a fixed-length workload generator.
- Accept a tokenizer through dependency injection rather than loading one internally.
- Generate a configurable number of `GenerationRequest` objects.
- Use a prompt seed and repeat its token sequence to construct prompts of the requested input length.
- Exclude special tokens when measuring the requested input length.
- Decode the generated token sequence back into a prompt string.
- Re-encode the decoded prompt and validate that the resulting token count matches the requested input length.
- Raise a clear error if the requested length cannot be reproduced exactly.
- Assign deterministic request IDs using the request index.
- Assign deterministic per-request seeds using the request index.
- Set each request's maximum generation length using the configured output length.
- Keep the generator independent of inference backends.

**Known limitations:**

- All requests currently share the same prompt.
- The generator does not implement request scheduling or concurrency.
- The tokenizer's token count may differ from the count reported by a backend if the backend adds special tokens.
- More specialised workload generators will be needed for evaluating caching and other optimisation techniques.

## `src/inference_lab/workloads/`

- Keep workload generation separate from backend execution.
- Support different workload patterns through independent generator implementations.
- Planned workload types include:
  - Fixed-length requests.
  - Variable-length requests.
  - Shared-prefix requests.
  - Long-prompt, short-generation requests.
  - Short-prompt, long-generation requests.
  - High-concurrency workloads.
  - Requests with variable arrival times.
- Introduce scheduling separately from workload generation.
- Do not assume that generating a batch of requests automatically simulates concurrent serving.

## `src/inference_lab/optimizations/`

- Organise optimisations by category rather than by inference backend.
- Each optimisation should have a clear configuration and implementation responsibility.
- Support both isolated optimisation experiments and combinations of multiple optimisations.
- Do not force all optimisations into an identical implementation interface when their underlying behaviour differs.
- Validate optimisation compatibility before execution.
- Reject combinations that are known to be unsupported.
- Warn when combinations have not been verified.
- Keep backend-specific implementation details inside the relevant backend integration.

### `optimizations/caching/`

- Cover prefix caching and KV-cache reuse.
- Evaluate cache hit rate, memory consumption, and latency improvements.
- Include workloads with shared prefixes.
- Distinguish cold-cache and warm-cache experiments.

### `optimizations/speculative/`

- Cover speculative decoding and related draft-model techniques.
- Evaluate acceptance rate, draft length, target-model verification cost, latency, and throughput.
- Use the PyTorch backend where direct control over draft-and-verify execution is required.
- Use vLLM where its supported speculative decoding implementations are being evaluated.

### `optimizations/quantization/`

- Cover different inference quantisation approaches.
- Initially use BF16 or FP16 as the reference precision.
- Evaluate lower-precision configurations such as INT8 and INT4.
- Measure memory consumption, throughput, latency, and output quality.
- Distinguish post-training quantisation from quantisation-aware training where applicable.

### `optimizations/parallelism/`

- Cover tensor parallelism, pipeline parallelism, and eventually data parallelism.
- Measure throughput, latency, communication overhead, and scaling efficiency.
- Start with single-GPU experiments before introducing distributed execution.

### `optimizations/disaggregation/`

- Reserve this category for prefill/decode disaggregation.
- Evaluate the performance impact of separating prefill and decode execution.
- Account for KV-cache transfer and communication overhead.
- Defer implementation until the basic single-GPU framework is working.

## `src/inference_lab/metrics/`

- Centralise metric definitions and aggregation.
- Keep metric collection separate from metric reporting.
- Measure latency, throughput, resource usage, and output quality.
- Planned metrics include:
  - Time to first token (TTFT).
  - Inter-token latency (ITL).
  - Time per output token (TPOT).
  - End-to-end request latency.
  - Median, P90, P95, and P99 latency.
  - Input tokens per second.
  - Output tokens per second.
  - Requests per second.
  - Peak GPU memory.
  - GPU utilisation.
  - KV-cache utilisation.
  - Output quality or task accuracy.
- Clearly document metric definitions and measurement boundaries.
- Avoid comparing measurements from different backends when their definitions or measurement boundaries are inconsistent.
- Keep warm-up execution outside measured benchmark intervals.

## `src/inference_lab/benchmarks/`

- Implement benchmark orchestration separately from backend execution.
- Support repeated experiment runs.
- Use identical workloads and generation settings when comparing configurations.
- Include warm-up runs before collecting measurements.
- Separate cold-cache and warm-cache measurements.
- Support baseline-versus-optimised comparisons.
- Record enough information to reproduce an experiment.

## `src/inference_lab/reporting/`

- Keep result analysis and presentation separate from experiment execution.
- Support comparisons between baseline and optimised configurations.
- Report performance improvements alongside resource and quality trade-offs.
- Avoid presenting throughput improvements without considering latency and output quality.

## `configs/`

- Store experiment configurations as YAML files.
- Separate model configurations, workload configurations, and experiment configurations.
- Keep configurations independent of implementation code.
- Make experiments reproducible by storing the exact configuration used.

## `tests/unit/`

- Test individual components independently.
- Use fake or mocked backends for testing the experiment runner.
- Mock vLLM rather than requiring a GPU for backend unit tests.
- Test invalid states and failure handling, not just successful execution.
- Verify that backend shutdown occurs even when generation fails.
- Use lightweight fake tokenizers when testing workload generation.

## `tests/integration/`

- Reserve for tests that verify multiple components working together.
- Keep GPU-dependent integration tests separate from ordinary unit tests.
- Test the complete configuration-to-execution-to-result workflow.
- Validate actual backend behaviour in a supported GPU environment.

## `results/`

- Store experiment outputs and benchmark results.
- Keep generated results out of version control by default.
- Associate each result with its experiment configuration and runtime metadata.
- Preserve enough information to reproduce and compare runs.

---

# Cross-Cutting Design Decisions

## Backend independence

The framework must not depend on a single inference engine. All backends implement the same abstract interface and exchange common request and response types.

## Separation of concerns

Configuration, workload generation, execution, optimisation implementations, metric collection, and reporting should remain separate responsibilities.

## Incremental implementation

Build and test the core framework before adding complex optimisation techniques. Start with a working baseline and introduce additional capabilities incrementally.

## Baseline-first evaluation

Every optimisation should be evaluated against a controlled baseline. Use the same model, workload, generation parameters, and hardware wherever possible.

## Reproducibility

Record model identifiers, model precision, backend and library versions, hardware details, workload parameters, optimisation settings, and random seeds.

## Hardware strategy

Develop the core framework locally where possible, but execute GPU-dependent experiments in a suitable Linux/NVIDIA environment.

## Future extensibility

The initial execution backends are vLLM and custom PyTorch. SGLang may be added later as another backend, without requiring changes to the common experiment interface.

## Deferred functionality

The following are deliberately deferred until the basic experiment workflow is established:

- Online request scheduling and realistic arrival-time simulation.
- Distributed and multi-node execution.
- Prefill/decode disaggregation.
- Advanced cache management.
- Full optimisation compatibility checking.
- Persistent experiment tracking and result databases.
- Automated benchmark reporting.
