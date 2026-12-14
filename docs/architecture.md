# System Architecture

## Overview

The Financial Research Copilot is a modular financial
research system combining SEC filing ingestion, semantic
retrieval, retrieval-augmented generation (RAG), LLM-driven
agent orchestration, and Model Context Protocol (MCP).

The application provides three independent execution interfaces:

- REST API for citation-grounded financial research.
- REST API for multi-step agent execution.
- MCP server for standardized financial tool access.

## System Architecture

```mermaid
flowchart TD
    CLIENT[API Client] --> API[FastAPI]
    API --> AUTH[API Key Authentication]
    AUTH --> LIMIT[Concurrency Control]

    LIMIT --> RAG[RAG Service]
    LIMIT --> AGENT[Agent Service]

    RAG --> RETRIEVAL[Semantic Retrieval]
    RAG --> LLM[LLM Client]

    AGENT --> LLM
    AGENT --> REGISTRY[Internal Tool Registry]

    MCPCLIENT[MCP Client] --> MCPSERVER[MCP Server]
    MCPSERVER --> TOOLS[Financial Research Tools]
    REGISTRY --> TOOLS

    TOOLS --> RETRIEVAL
    TOOLS --> SEC[SEC EDGAR]
    TOOLS --> CALCULATOR[Financial Calculator]

    RETRIEVAL --> EMBEDDING[Embedding Model]
    RETRIEVAL --> STORE[Persistent Vector Store]

    LLM --> PROVIDER[OpenAI Responses API]
    LLM --> METRICS[Logging and Metrics]
```

## Architectural Components

| Component | Responsibility |
|---|---|
| `api/` | REST endpoints, schemas, authentication, concurrency control, and error handling |
| `services/` | Application-level RAG, agent, and readiness orchestration |
| `generation/` | LLM requests, structured generation, and citation validation |
| `tools/` | Reusable financial research functions |
| `mcp_server/` | MCP server and asynchronous client |
| `observability/` | Latency, token usage, and estimated cost metrics |
| `experiments/` | Evaluation and integration experiments |
| `tests/` | Unit, integration, and regression tests |

## Document Ingestion and Retrieval

The document processing pipeline converts SEC filings into
searchable financial research resources.

```mermaid
flowchart LR
    SEC[SEC EDGAR] --> HTML[Filing HTML]
    HTML --> TEXT[Text Extraction]
    TEXT --> CHUNK[Document Chunking]
    CHUNK --> DEDUP[Deduplication]
    DEDUP --> EMBED[Embedding Generation]
    EMBED --> STORE[Persistent Vector Store]
```

### Design Decisions

- Extracted filing text from SEC HTML documents.
- Preserved document metadata and source provenance.
- Implemented paragraph-aware and sentence-aware chunking.
- Removed exact-text duplicate chunks.
- Generated embeddings using `all-MiniLM-L6-v2`.
- Used cosine similarity for semantic ranking.
- Persisted embeddings, chunks, and manifest metadata locally.
- Cached initialized embedding models and retrieval resources.

The current vector store consists of:

| File | Purpose |
|---|---|
| `manifest.json` | Vector store metadata |
| `chunks.json` | Document chunks and source information |
| `embeddings.npz` | Stored document embeddings |

The retrieval implementation currently uses a local vector
store rather than an external vector database.

## Retrieval-Augmented Generation

The RAG pipeline answers questions using retrieved
financial evidence.

### Execution Flow

1. Validate the research question and retrieval parameters.
2. Generate an embedding for the question.
3. Retrieve the top-K relevant document chunks.
4. Construct the evidence context.
5. Submit the question and evidence to the LLM.
6. Parse the structured response.
7. Validate citations and insufficient-evidence indicators.
8. Return the answer and supporting source passages.

### Response Contract

The RAG response includes:

- Generated answer.
- Retrieved source passages.
- Cited source identifiers.
- Citation validity indicator.
- Insufficient-evidence indicator.

Citation validation checks structural consistency between
the answer and its referenced sources. It does not independently
guarantee that every financial claim is factually correct.

## Financial Research Agent

The agent extends the RAG system with dynamic tool selection
and iterative execution.

### Supported Tools

| Tool | Responsibility |
|---|---|
| `search_filings` | Semantic retrieval of financial evidence |
| `calculate_percentage_change` | Deterministic relative percentage calculations |
| `get_latest_filing` | SEC filing metadata retrieval |

### Agent Execution Loop

```mermaid
flowchart TD
    START[Research Question] --> LLM[LLM Request]
    LLM --> DECISION{Tool Calls Requested?}

    DECISION -->|No| ANSWER[Final Answer]
    DECISION -->|Yes| LIMIT{Within Execution Limits?}

    LIMIT -->|No| ERROR[Execution Limit Error]
    LIMIT -->|Yes| VALIDATE[Validate Tool Arguments]

    VALIDATE --> EXECUTE[Execute Tool]
    EXECUTE --> RESULT[Serialize Tool Result]
    RESULT --> LLM
```

### Execution Safeguards

- Registered tool schemas.
- Schema-level and business-level input validation.
- Configurable iteration limits.
- Configurable tool-call limits.
- Structured tool execution results.
- Recovery from supported tool-level failures.
- Retrieval context budgeting.
- Financial reasoning instructions distinguishing units,
  fiscal periods, relative changes, and percentage-point changes.

Tool calls are currently executed sequentially.

## Model Context Protocol

The MCP server exposes the same financial research functions
through a standardized tool interface.

The MCP client supports asynchronous session management,
tool discovery, and repeated execution within a persistent
session.

The agent currently uses an internal tool registry rather
than MCP-based tool discovery and execution.

See [MCP Integration](mcp.md) for implementation details.

## Reliability Architecture

### LLM Request Handling

The LLM client implements:

- Configurable provider request timeouts.
- Bounded retries.
- Exponential backoff with jitter.
- Transient failure detection.
- Non-retryable authentication and quota error handling.
- Structured application exceptions.
- Response validation.

### API Error Handling

| Condition | HTTP Status |
|---|---|
| Invalid application input | 400 |
| Missing or invalid API key | 401 |
| Request schema validation failure | 422 |
| Agent execution limit reached | 422 |
| Unexpected internal failure | 500 |
| LLM provider or response failure | 502 |
| Retrieval unavailable | 503 |
| Authentication not configured | 503 |
| Concurrent request capacity exceeded | 503 |

Application error responses avoid exposing internal
exception details to API consumers.

## Security and Concurrency

Research endpoints require a shared API key supplied
through the `X-API-Key` request header.

Credential comparison uses `secrets.compare_digest`
to mitigate timing-based comparison attacks.

A shared bounded semaphore limits concurrent RAG and
agent requests to two per application process.

Requests exceeding capacity are rejected immediately
with HTTP 503 and a `Retry-After` header.

Execution slots are released through context-manager
cleanup, including when service execution raises an exception.

## Observability

The current observability implementation records:

- LLM operation and model.
- Request latency.
- Input, output, and total token usage.
- Estimated API cost when pricing is configured.
- Execution success or failure.

Persistent request-level tracing and cross-component
correlation are planned.

## Architectural Trade-offs

| Decision | Benefit | Limitation |
|---|---|---|
| Local vector store | Simple deployment and reproducibility | Limited corpus scalability |
| CPU-only embeddings | Smaller container footprint | Lower potential inference throughput |
| Synchronous research endpoints | Simpler execution model | Limited concurrency scalability |
| Sequential agent tools | Predictable execution | Higher latency for independent tools |
| Shared API key | Simple access control | No individual user identity |
| Process-local semaphore | Lightweight overload protection | No distributed coordination |
| Independent MCP interface | Reusable standardized tools | Agent integration remains incomplete |

## Future Architecture

Planned engineering improvements include:

- Persistent request and agent execution tracing.
- MCP-based agent tool discovery and execution.
- Database-backed resource management.
- Automated filing ingestion and background jobs.
- Distributed concurrency and rate limiting.
- End-to-end execution deadlines and cost budgets.
- Multi-company financial data normalization.
- Reproducible performance and load testing.