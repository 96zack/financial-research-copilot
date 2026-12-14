# Evaluation and Performance

## Overview

The Financial Research Copilot includes evaluation frameworks
covering five dimensions:

1. Semantic retrieval quality.
2. RAG answer quality and reliability.
3. Agent execution behavior.
4. MCP integration and tool performance.
5. Application and infrastructure validation.

Evaluation results are reported separately from software
regression tests.

Passing automated tests verifies specified software behavior
but does not establish general financial reasoning accuracy.

## Retrieval Evaluation

### Methodology

Retrieval quality was evaluated using three manually labeled
financial research questions and top-10 candidate pools.

Relevant document chunks were identified manually.

The evaluation utilities support:

- Precision@K.
- Recall@K.
- Reciprocal rank.
- Mean reciprocal rank.
- Exact-text duplicate detection.

Recall measurements based on candidate pools should not
be interpreted as exhaustive corpus-level recall.

### Metrics

Precision@K measures the proportion of retrieved documents
identified as relevant.

Reciprocal rank measures the inverse rank of the first
relevant result.

Mean reciprocal rank averages reciprocal rank across
evaluation questions.

### Chunking and Deduplication Experiment

The document processing pipeline was refined through
exact-text deduplication and sentence-aware splitting
of oversized paragraphs.

| Metric | Earlier Corpus | Refined Corpus |
|---|---:|---:|
| Document chunks | 311 | 305 |
| Exact duplicate groups | 6 | 0 |
| Precision@3 | 0.889 | 0.778 |
| MRR@3 | 1.000 | 0.833 |

### Findings

Deduplication eliminated redundant document chunks,
but the observed retrieval metrics declined.

The changes improved corpus hygiene without guaranteeing
better semantic ranking.

Gross-margin questions revealed that short, semantically
similar passages could outrank more informative passages
containing numerical evidence and explanatory context.

Potential improvements include:

- Context-aware document chunking.
- Hybrid retrieval.
- Reranking.
- Larger fixed relevance datasets.
- More systematic evaluation of chunking parameters.

Because multiple document processing changes were introduced,
their independent effects cannot be isolated from this experiment.

## RAG Evaluation

### Methodology

The RAG evaluation used five financial research questions
against the locally indexed Apple filing corpus.

The framework evaluates execution reliability separately
from answer quality.

### Evaluation Dimensions

| Metric | Purpose |
|---|---|
| Execution success | Whether the pipeline completes successfully |
| Citation validity | Whether source references are structurally valid |
| Citation coverage | Whether material claims are supported by citations |
| Citation precision | Whether cited evidence supports the associated claims |
| Grounding score | Degree of answer support from retrieved evidence |
| Abstention accuracy | Whether the system correctly handles insufficient evidence |

### Results

| Metric | Observed Result |
|---|---:|
| Evaluation cases | 5 |
| Execution success rate | 100% |
| Citation validity rate | 100% |
| Citation coverage | 80% |
| Citation precision | 100% |
| Grounding score | 96% |
| Abstention accuracy | 100% |

### Findings

The evaluated responses generally remained grounded in
the retrieved financial evidence.

Citation coverage remained below 100%, indicating that
valid citations alone do not guarantee complete attribution
of every material claim.

The evaluation dataset is too small to establish general
production-level financial reasoning accuracy.

LLM-based evaluation may also introduce evaluator bias.

## Agent Evaluation

### Methodology

The agent evaluation framework measures tool selection
and execution behavior across six financial research cases.

The evaluation considers:

- Required tool selection.
- Expected execution sequence.
- Tool execution success.
- Recovery from supported tool failures.
- Excess tool calls.
- Execution rounds.
- LLM token consumption.
- End-to-end latency.

### Baseline and Optimized Agent

Prompt refinement and retrieval context budgeting were
introduced to improve execution efficiency.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Evaluation cases | 6 | 6 |
| Behavioral pass rate | 100% | 100% |
| Total LLM tokens | 15,942 | 15,102 |
| Mean latency | 4.13 s | 4.47 s |
| Mean execution rounds | 1.00 | 1.33 |
| Mean excess tool calls | 0.00 | 0.17 |

### Findings

Aggregate token consumption declined by approximately
5.3% while the observed behavioral pass rate remained
unchanged.

However, the optimized agent required more execution
rounds and experienced higher mean latency.

The results illustrate a trade-off between context
consumption, retrieval strategy, and execution efficiency.

Prompt changes and context budgeting were introduced
together, preventing independent attribution of their effects.

Behavioral evaluation does not independently guarantee
the factual correctness of generated financial answers.

## MCP Evaluation

### Methodology

Seven live integration scenarios were used to validate:

- Server initialization and tool discovery.
- Deterministic financial calculations.
- SEC filing metadata retrieval.
- Cold semantic retrieval.
- Warm semantic retrieval.
- Schema and business-level validation.
- Recovery following tool-level failures.

All seven scenarios behaved as expected.

### Observed Performance

| Operation | Latency |
|---|---:|
| Server initialization | 2,511.49 ms |
| Calculator | 2.57 ms |
| SEC metadata retrieval | 127.66 ms |
| Cold semantic search | 761.91 ms |
| Warm semantic search | 29.42 ms |

The observed warm search was approximately 25.9 times
faster than the cold search.

Persistent sessions enabled reuse of initialized models
and retrieval resources.

Cold and warm searches used different queries, so the
observed difference cannot be attributed exclusively
to resource caching.

## Container Optimization

### Objective

Reduce the deployment footprint for CPU-only financial
research workloads.

### Implementation

- Selected CPU-specific PyTorch dependencies on Linux.
- Removed unnecessary CUDA-related dependencies.
- Used BuildKit dependency caching.
- Installed production dependencies only.
- Externalized runtime data and model resources.

### Results

| Metric | Original | Optimized | Reduction |
|---|---:|---:|---:|
| Local image disk usage | 9.62 GB | 1.68 GB | 82.5% |
| Local image content size | 3.38 GB | 344 MB | 89.8% |
| Dependency layer | 6.02 GB | 1.12 GB | 81.4% |
| Virtual environment | 5.6 GiB | 1.1 GiB | 80.4% |

The optimized x86-64 image deployed to EC2 reported
approximately 1.81 GB of disk usage.

Multiple optimizations were introduced together, so
the independent contribution of each change was not measured.

## Cloud Deployment Evaluation

### Infrastructure

Cloud validation was conducted on an AWS EC2 t3.small
instance with:

- 2 vCPUs.
- 2 GiB RAM.
- 20 GiB gp3 storage.
- 2 GiB swap.
- CPU-only embedding inference.

### Version 0.1.1

| Metric | Result |
|---|---:|
| Cold RAG request | 6.541 s |
| Warm RAG request | 2.066 s |
| Agent request | 4.310 s |
| Post-agent container memory | 483 MiB |
| Container restarts | 0 |
| OOM termination | False |

The repeated RAG question showed an observed latency
reduction of approximately 68.4%.

The measurement was based on individual requests and
does not establish a statistically robust caching benefit.

### Version 0.1.2

Version 0.1.2 introduced API authentication, concurrency
protection, and authentication readiness checks.

| Validation | Result |
|---|---|
| Missing API key: RAG | HTTP 401 |
| Missing API key: agent | HTTP 401 |
| Incorrect API key: RAG | HTTP 401 |
| Public liveness | HTTP 200 |
| Public readiness | HTTP 200 |
| Authenticated RAG | HTTP 200 |
| Authenticated agent | HTTP 200 |

### Performance Observations

| Metric | Version 0.1.1 | Version 0.1.2 |
|---|---:|---:|
| RAG first-request latency | 6.541 s | 5.563 s |
| Agent latency | 4.310 s | 3.445 s |
| Post-agent container memory | 483 MiB | 518.9 MiB |
| Container restarts | 0 | 0 |
| OOM termination | False | False |

These observations are not controlled performance
comparisons.

Agent questions differed between versions, and the
measurements may be affected by model caching, provider
latency, and generated response length.

## Financial Research Case Study

### Question

What was the relative percentage change in Apple's
total gross margin percentage from FY2025 to FY2026?

### Agent Execution

1. Retrieved gross margin evidence from Apple's FY2026 10-K.
2. Extracted FY2025 and FY2026 gross margin percentages.
3. Executed the percentage-change calculator.
4. Generated the answer with SEC source attribution.

### Calculation

- FY2025 gross margin percentage: 46.9%.
- FY2026 gross margin percentage: 48.8%.
- Relative percentage change: 4.05117%.
- Absolute percentage-point change: 1.9 pp.

### Observed Execution Metrics

| Metric | Result |
|---|---:|
| Agent iterations | 2 |
| Tool calls | 2 |
| Successful tool calls | 2 |
| Excess tool calls | 0 |
| Direct evidence rank | 1 |
| Reciprocal rank | 1.00 |
| End-to-end latency | 3.445 s |

The agent correctly distinguished relative percentage
change from percentage-point change.

## Software Regression Testing

| Milestone | Passing Tests |
|---|---:|
| CPU-optimized Docker and readiness | 761 |
| API authentication | 794 |
| Concurrency protection | 806 |
| Authentication readiness | 816 |

The regression suite covers application components,
API contracts, integration behavior, authentication,
concurrency cleanup, and readiness decisions.

Concurrency behavior was verified using deterministic
thread-based tests.

Sustained concurrent cloud load testing has not yet
been performed.

## Reproducing Evaluations

Run the RAG evaluation:

```bash
uv run python -m experiments.rag_eval_runner
```

Run the agent evaluation:

```bash
uv run python -m experiments.agent_eval_runner
```

Run the MCP integration experiment:

```bash
uv run python -m experiments.mcp_experiment
```

Run software regression tests:

```bash
uv run pytest -q
```

The RAG evaluation report is saved locally to:

```text
data/evaluation/rag_eval_reliability.json
```

Evaluation experiments require appropriate runtime
configuration, financial data resources, and provider
credentials where applicable.

## Evaluation Limitations

- Small and domain-specific evaluation datasets.
- Single indexed Apple filing corpus.
- Candidate-pool-based retrieval relevance judgments.
- Potential bias from LLM-based answer evaluation.
- Limited financial reasoning and failure scenario coverage.
- No statistically robust latency benchmarks.
- No sustained concurrent load testing.
- Post-request memory snapshots rather than peak profiling.
- Multiple simultaneous optimization changes.
- No independent attribution of individual optimizations.

## Future Evaluation Work

- Expand financial research question coverage.
- Establish fixed retrieval relevance benchmarks.
- Add ambiguous financial terminology cases.
- Evaluate multi-company and multi-period reasoning.
- Measure unsupported claims and citation completeness.
- Compare alternative retrieval and reranking methods.
- Collect latency distributions and throughput metrics.
- Profile peak memory under concurrent workloads.
- Integrate deterministic evaluation checks into CI.
- Persist request-level traces for failure analysis.