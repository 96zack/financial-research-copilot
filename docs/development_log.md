# Development Log

## Overview

This document records the engineering milestones,
implementation decisions, and lessons learned during
the development of the Financial Research Copilot.

The project follows an incremental development approach
combining implementation, automated testing, evaluation,
and deployment validation.

## Week 1 — Software Engineering Foundations

### Deliverables

- Initialized the Python project.
- Configured uv dependency management.
- Configured Ruff linting and formatting.
- Established pytest testing conventions.
- Implemented an initial FastAPI application.
- Introduced Pydantic request and response schemas.
- Configured GitHub Actions CI.
- Established branch-based development and pull requests.

### Engineering Lessons

- Reproducible dependency management.
- Request validation and API contracts.
- Separation of application code and tests.
- Continuous integration as a regression safeguard.
- Incremental development through small commits.

## Week 2 — SEC Filing Ingestion

### Deliverables

- Implemented SEC filing metadata retrieval.
- Constructed filing document URLs.
- Downloaded SEC filing HTML.
- Extracted financial document text.
- Implemented an end-to-end filing ingestion workflow.
- Added mocked HTTP and ingestion tests.

### Engineering Lessons

- External API integration.
- HTTP request failure handling.
- Separation of retrieval and transformation logic.
- Mocking external dependencies.
- Preserving financial document provenance.

## Week 3 — Document Processing

### Deliverables

- Implemented fixed-length text chunking.
- Introduced overlapping document chunks.
- Implemented paragraph-aware chunking.
- Compared alternative chunking strategies.
- Preserved document metadata.
- Introduced deterministic chunk identifiers.

### Engineering Lessons

Fixed-length chunking provides predictable chunk sizes
but can separate related financial statements.

Paragraph-aware chunking preserves document structure
but may introduce substantial chunk-size variation.

Chunking strategy should be evaluated against retrieval
quality rather than selected solely through text statistics.

## Week 4 — Semantic Retrieval

### Deliverables

- Integrated Sentence Transformers.
- Generated financial document embeddings.
- Implemented cosine similarity.
- Implemented top-K semantic ranking.
- Built a persistent local vector store.
- Added exact-text deduplication.
- Introduced sentence-aware splitting.
- Implemented retrieval evaluation metrics.

### Evaluation Results

| Metric | Earlier Corpus | Refined Corpus |
|---|---:|---:|
| Indexed chunks | 311 | 305 |
| Exact duplicate groups | 6 | 0 |
| Precision@3 | 0.889 | 0.778 |
| MRR@3 | 1.000 | 0.833 |

### Engineering Lessons

Removing redundant chunks improved corpus hygiene but
did not improve every measured retrieval metric.

Short, semantically similar passages could outrank
more informative passages containing financial evidence.

Retrieval improvements require fixed evaluation datasets
and careful measurement of trade-offs.

## Week 5 — Retrieval-Augmented Generation

### Deliverables

- Integrated the OpenAI Responses API.
- Constructed evidence-grounded financial prompts.
- Implemented structured answer generation.
- Introduced source identifiers and citations.
- Added citation consistency validation.
- Implemented insufficient-evidence handling.
- Developed initial RAG evaluation utilities.

### Engineering Lessons

Retrieval quality and generation quality are distinct
components of an evidence-grounded research system.

A structurally valid citation does not necessarily
establish factual grounding.

Financial research systems must distinguish unsupported
claims from insufficient available evidence.

## Week 6 — Reliability and Agent Foundations

### Deliverables

- Implemented application-specific exceptions.
- Added bounded LLM request retries.
- Implemented exponential backoff with jitter.
- Distinguished retryable and non-retryable failures.
- Added latency and token usage metrics.
- Introduced estimated API cost calculation.
- Developed financial tool schemas and a tool registry.
- Added schema-level and business-level validation.
- Implemented initial agent execution controls.

### RAG Evaluation Results

| Metric | Result |
|---|---:|
| Evaluation cases | 5 |
| Execution success rate | 100% |
| Citation coverage | 80% |
| Citation precision | 100% |
| Grounding score | 96% |
| Abstention accuracy | 100% |

### Engineering Lessons

Reliable LLM applications require explicit failure
classification and bounded retry behavior.

Authentication and insufficient-quota failures should
not be treated as ordinary transient errors.

Execution reliability should be measured separately
from generated answer quality.

## Week 7 — Financial Research Agent and MCP

### Deliverables

- Implemented iterative agent orchestration.
- Integrated deterministic financial calculations.
- Added semantic retrieval as an agent tool.
- Implemented configurable execution limits.
- Added structured tool results and failure recovery.
- Developed agent behavioral evaluation metrics.
- Refined financial reasoning instructions.
- Introduced retrieval context budgeting.
- Implemented a FastMCP server.
- Implemented an asynchronous MCP client.
- Validated persistent MCP sessions.

### Agent Evaluation Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| Behavioral pass rate | 100% | 100% |
| Total LLM tokens | 15,942 | 15,102 |
| Mean latency | 4.13 s | 4.47 s |

Token consumption declined by approximately 5.3%,
while observed latency increased.

### MCP Evaluation Results

- Seven integration scenarios behaved as expected.
- Cold semantic search: 761.91 ms.
- Warm semantic search: 29.42 ms.

### Engineering Lessons

Agent execution requires explicit boundaries around
tool selection, execution rounds, and failure recovery.

Deterministic tools improve numerical reliability for
financial calculations.

Persistent sessions enable reuse of expensive initialized
resources.

Tool interoperability and agent orchestration are
separate architectural concerns.

### Next Priorities

Persistent request tracing and MCP-based agent execution
were prioritized for subsequent development.

## Week 8 — REST API and Cloud Deployment

### Day 37 — API Contracts

- Defined structured research request models.
- Defined RAG and agent response schemas.
- Added request parameter constraints.
- Enhanced the health endpoint.
- Added 74 automated test cases.

### Day 38 — REST Endpoints and Error Handling

- Exposed RAG through `/v1/rag`.
- Exposed agent execution through `/v1/agent`.
- Introduced service-layer orchestration.
- Implemented centralized application error handling.
- Removed the original mock `/ask` endpoint.
- Added 89 automated test cases.

### Day 39 — Integration Testing and Containerization

- Implemented end-to-end API integration tests.
- Validated retrieval and generation orchestration.
- Validated agent execution and tool continuation.
- Tested the application through a local HTTP server.
- Created the initial Docker image.
- Validated containerized application startup.

The initial local Docker image consumed approximately
9.62 GB of disk space.

### Day 40 — Container Optimization and Readiness

- Investigated dependency and image layer sizes.
- Identified unnecessary CUDA-related dependencies.
- Configured CPU-specific PyTorch dependencies.
- Introduced BuildKit dependency caching.
- Externalized vector store configuration.
- Configured persistent model caching.
- Implemented the `/ready` endpoint.
- Added resource configuration and readiness tests.

| Metric | Original | Optimized |
|---|---:|---:|
| Local image disk usage | 9.62 GB | 1.68 GB |
| Local image content size | 3.38 GB | 344 MB |
| Virtual environment | 5.6 GiB | 1.1 GiB |

The observed image disk usage reduction was 82.5%.

The full regression suite reached 761 passing tests.

### Day 41 — AWS Cloud Deployment

- Provisioned an AWS EC2 t3.small development instance.
- Configured private SSH access.
- Installed Docker and BuildKit.
- Configured 2 GiB swap.
- Transferred committed source and runtime resources.
- Built the optimized x86-64 Docker image.
- Configured persistent model caching.
- Deployed the application through a loopback-bound port.
- Established remote access through an SSH tunnel.
- Validated live RAG and agent requests.

| Metric | Observed Result |
|---|---:|
| EC2 image disk usage | 1.81 GB |
| Cold RAG latency | 6.541 s |
| Warm RAG latency | 2.066 s |
| Agent latency | 4.310 s |
| Post-agent container memory | 483 MiB |
| Container restarts | 0 |

The application completed the tested workload without
an out-of-memory termination.

### Day 42 — Authentication and Concurrency

- Implemented shared API key authentication.
- Used constant-time credential comparison.
- Protected both research endpoints.
- Added process-local concurrency protection.
- Implemented automatic execution-slot cleanup.
- Added overload responses with retry guidance.
- Extended readiness checks to include authentication.
- Updated existing integration tests.
- Added 55 automated test cases.
- Rebuilt and deployed version 0.1.2.
- Validated unauthorized and authenticated remote requests.

| Metric | Result |
|---|---:|
| Full regression tests | 816 passed |
| Unauthorized research requests | HTTP 401 |
| Health and readiness | HTTP 200 |
| Authenticated RAG | HTTP 200 |
| Authenticated agent | HTTP 200 |
| RAG first-request latency | 5.563 s |
| Agent latency | 3.445 s |
| Post-request container memory | 518.9 MiB |
| Container restarts | 0 |
| OOM termination | False |

### Week 8 Engineering Lessons

- API contracts establish explicit application boundaries.
- Integration tests complement isolated unit tests.
- Container dependency selection affects deployment cost
  and resource requirements.
- Persistent model caching reduces repeated initialization work.
- Liveness and readiness represent different system conditions.
- Authentication and concurrency control address different
  reliability and security requirements.
- Process-local safeguards do not establish distributed scalability.
- Cloud smoke tests do not replace sustained load testing.
- Versioned images provide a practical rollback mechanism.

### Week 8 Outcome

The project progressed from a locally executable research
pipeline to a cloud-validated, containerized REST application
with authentication and concurrency safeguards.

The application remains a private development deployment.

## Week 9 — Persistent Observability

### Planned Objectives

- Introduce request-level trace identifiers.
- Record agent execution steps.
- Correlate LLM and tool execution metrics.
- Persist structured execution traces.
- Track request-level latency, token usage, and estimated cost.
- Improve failure diagnosis across application components.

## Week 10 — MCP Agent Integration

### Planned Objectives

- Introduce MCP-based tool discovery.
- Convert discovered schemas into LLM tool definitions.
- Implement an MCP execution adapter.
- Integrate persistent sessions into agent orchestration.
- Normalize tool results and failures.
- Compare internal and MCP-based execution behavior.

## Week 11 — Evaluation Expansion

### Planned Objectives

- Expand financial research evaluation cases.
- Introduce more challenging financial terminology.
- Improve retrieval relevance judgments.
- Evaluate additional agent failure scenarios.
- Establish reproducible performance benchmarks.
- Introduce concurrent workload testing.

## Week 12 — Application Consolidation

### Planned Objectives

- Refine application architecture.
- Consolidate documentation.
- Improve reproducibility.
- Review remaining reliability limitations.
- Prepare a more complete portfolio release.

Future milestones may be adjusted based on engineering
findings and relevant job requirements.