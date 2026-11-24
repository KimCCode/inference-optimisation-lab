# Future Work and Deferred Features

This document tracks features and improvements that have been intentionally deferred during the initial development of the Inference Optimisation Lab.

The goal is to keep the current implementation focused on establishing a reliable, testable benchmarking framework before expanding its optimisation coverage.

## 1. Token-Aware Prefix Caching Workloads

**Status:** Deferred

**Current approach:** Shared-prefix workloads are generated using a common text prefix and unique suffixes. The workload generator does not currently guarantee a specific shared token count.

**Planned improvements:**
- Integrate the model tokenizer into workload preparation.
- Allow workloads to specify the desired shared prefix length in tokens.
- Verify that generated prompts share the expected token IDs.
- Account for vLLM's KV cache block size when constructing shared prefixes.
- Ensure the shared prefix contains enough complete matching token blocks to make cache reuse measurable.

**Reason for deferral:** The current string-based workload is sufficient to establish the prefix caching integration and experiment workflow. Token-aware generation adds tokenizer dependencies and additional validation that are not necessary for the initial framework.

## 2. Online Serving Backend

**Status:** Deferred

**Current approach:** The vLLM backend uses the offline `LLM.generate()` API.

**Planned improvements:**
- Add support for running or connecting to a vLLM server.
- Send requests through its OpenAI-compatible HTTP API.
- Support configurable request arrival patterns and client concurrency.
- Capture request-level latency measurements, including:
  - Time to first token (TTFT)
  - Time per output token (TPOT)
  - Inter-token latency (ITL)
  - End-to-end request latency

**Reason for deferral:** The offline API is sufficient for initial controlled comparisons of generation throughput and prefix caching. Online serving introduces additional complexity around request scheduling, concurrency, streaming, and latency measurement.

## 3. More Realistic Workload Generation

**Status:** Deferred

**Current approach:** Workloads generate a predetermined list of requests. The `concurrency` configuration is not currently enforced by the offline backend.

**Planned improvements:**
- Add configurable request arrival distributions.
- Support bursty and Poisson-style arrival patterns.
- Configure prompt and output token length distributions.
- Support mixed workloads containing different request types.
- Introduce controlled client concurrency for online benchmarks.

**Reason for deferral:** Fixed workloads provide a simpler and more reproducible starting point. More realistic traffic patterns become important when evaluating online serving performance.

## 4. Additional Inference Backends

**Status:** Deferred

**Planned improvements:**

- **Custom PyTorch backend:** Provide lower-level control for implementing and evaluating inference algorithms that may not be directly exposed by existing serving engines.
- **SGLang backend:** Enable comparisons between different inference serving frameworks.

**Reason for deferral:** vLLM provides a mature starting point with built-in support for several inference optimisations. Additional backends would increase implementation and maintenance requirements before the core framework is established.

## 5. Speculative Decoding

**Status:** Configuration defined; backend integration deferred

**Planned improvements:**
- Map speculative decoding configuration to supported vLLM options.
- Support draft model selection and speculative token counts.
- Record acceptance rates and draft/verification statistics where available.
- Explore adaptive speculative decoding strategies.
- Consider a custom implementation for experiments requiring lower-level control.

**Reason for deferral:** Prefix caching is the initial optimisation being integrated and evaluated. Speculative decoding introduces additional model compatibility, configuration, and measurement considerations.

## 6. Quantisation

**Status:** Configuration defined; backend integration deferred

**Planned improvements:**
- Support available vLLM quantisation methods.
- Evaluate weight and KV cache quantisation where supported.
- Compare memory consumption, throughput, latency, and output quality.
- Explore post-training quantisation and potentially quantisation-aware training.

**Reason for deferral:** Quantisation requires method-specific configuration and quality evaluation. It is better introduced after the baseline benchmarking and result comparison workflows are established.

## 7. Parallelism and Distributed Execution

**Status:** Configuration defined; execution support deferred

**Planned improvements:**
- Implement and benchmark tensor parallelism.
- Explore pipeline parallelism.
- Evaluate data parallel serving.
- Measure scaling efficiency and communication overhead.
- Extend experiment execution to multiple GPUs and, eventually, multiple nodes.

**Reason for deferral:** The initial framework targets single-GPU experiments. Distributed execution introduces hardware, process coordination, and measurement complexity that is outside the current scope.

## 8. Prefill/Decode Disaggregation

**Status:** Deferred

**Planned improvements:**
- Explore separate prefill and decode workers.
- Implement or integrate KV cache transfer between workers.
- Evaluate scheduling and resource allocation strategies.
- Measure communication overhead and end-to-end performance.

**Reason for deferral:** Disaggregation is a serving-architecture optimisation that requires distributed execution and more sophisticated workload generation.

## 9. Advanced KV Cache Analysis

**Status:** Deferred

**Planned improvements:**
- Collect prefix cache hit and reuse statistics.
- Measure KV cache memory utilisation.
- Evaluate cache eviction policies.
- Investigate cache behaviour under memory pressure.
- Compare cache performance across different workload shapes.

**Reason for deferral:** The initial objective is to establish whether enabling prefix caching changes benchmark performance. More detailed cache instrumentation can be added when the basic experiment workflow is stable.

## 10. Benchmarking and Reporting Improvements

**Status:** Deferred

**Planned improvements:**
- Add confidence intervals and statistical significance analysis.
- Support configurable benchmark repetitions and larger experiment suites.
- Generate plots for throughput, latency, and memory comparisons.
- Track output quality when comparing decoding or quantisation techniques.
- Improve experiment comparability checks and result visualisation.

**Reason for deferral:** The current JSON result storage and comparison script provide the basic functionality needed to evaluate initial experiments. More advanced analysis can follow once more optimisation techniques are supported.

---

## Suggested Implementation Order

The following is a suggested order for revisiting deferred work. It is not a commitment to implement every feature.

1. Token-aware prefix caching workloads.
2. Online serving backend and realistic request concurrency.
3. Request-level latency and cache instrumentation.
4. Speculative decoding integration.
5. Quantisation integration.
6. Additional inference backends.
7. Multi-GPU parallelism and distributed execution.
8. Prefill/decode disaggregation.
9. Advanced statistical analysis and reporting.

## Guiding Principle

New features should be introduced incrementally. Each optimisation should have a clearly defined configuration, implementation, validation strategy, and set of relevant benchmark metrics.

The framework should prioritise reproducible experiments and meaningful comparisons over supporting a large number of optimisations prematurely.