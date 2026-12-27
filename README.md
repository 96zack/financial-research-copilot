# Financial Research Copilot

An AI-powered financial research assistant that analyzes SEC
filings, retrieves relevant financial evidence, and answers
investment research questions through retrieval-augmented
generation (RAG) and multi-step agent execution.

The project combines financial domain knowledge, LLM
orchestration, semantic retrieval, evaluation frameworks,
and backend engineering to build a deployable financial
research system.

**Current release:** v0.1.2 — Cloud-validated development release

## Key Features

- **SEC Filing Ingestion:** Retrieved and processed SEC filings
  into structured, searchable document chunks.
- **Semantic Retrieval:** Implemented embedding-based retrieval
  using Sentence Transformers and a persistent vector store.
- **Retrieval-Augmented Generation:** Generated evidence-grounded
  financial answers with structured citations and abstention.
- **Financial Research Agent:** Enabled LLM-driven tool selection,
  multi-step reasoning, and deterministic financial calculations.
- **MCP Integration:** Exposed reusable financial research tools
  through a standardized Model Context Protocol interface.
- **Evaluation:** Developed retrieval, RAG, and agent evaluation
  frameworks to measure quality and execution reliability.
- **Cloud Deployment:** Containerized and deployed the application
  to AWS EC2 with authentication, concurrency safeguards,
  and health monitoring.

## Architecture

```mermaid
flowchart TD
    U[User / API Client] --> API[FastAPI]
    API --> AUTH[Authentication]
    AUTH --> LIMIT[Concurrency Control]

    LIMIT --> RAG[RAG Service]
    LIMIT --> AGENT[Agent Service]

    RAG --> SEARCH[Semantic Retrieval]
    RAG --> LLM[OpenAI API]

    AGENT --> LLM
    AGENT --> REG[Internal Tool Registry]

    MCP[MCP Client] --> SERVER[MCP Server]
    SERVER --> TOOLS[Shared Financial Tools]
    REG --> TOOLS

    TOOLS --> SEARCH
    TOOLS --> SEC[SEC EDGAR]
    TOOLS --> CALC[Financial Calculator]

    SEARCH --> EMB[Embedding Model]
    SEARCH --> VS[Persistent Vector Store]
```

The RAG pipeline, research agent, and MCP server share
financial research components while providing separate
execution interfaces.

The agent currently uses an internal tool registry.
MCP-based agent orchestration is planned.
## Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System design, execution flows, and engineering trade-offs |
| [Deployment](docs/deployment.md) | Local and AWS deployment, security, monitoring, and rollback |
| [Evaluation](docs/evaluation.md) | Research quality, experimental results, and performance analysis |
| [MCP Integration](docs/mcp.md) | Tool interoperability, persistent sessions, and integration design |
| [Development Log](docs/development_log.md) | Engineering milestones and lessons learned |
| [Observability](docs/observability.md) | Execution tracing, telemetry and operational analytics |
## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI, Pydantic |
| LLM | OpenAI Responses API |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Retrieval | NumPy, cosine similarity, top-K ranking |
| Agent | LLM tool calling, custom orchestration |
| Tool interoperability | MCP, FastMCP |
| Financial data | SEC EDGAR |
| Infrastructure | Docker, AWS EC2, Linux |
| Testing and CI | pytest, Ruff, GitHub Actions |
| Dependency management | uv |

## Getting Started

### Installation

Prerequisites: Python 3.11+ and uv.

```bash
git clone https://github.com/96zack/financial-research-copilot.git
cd financial-research-copilot
uv sync --locked
```

### Configuration

Create a local environment configuration:

```bash
cp .env.example .env
```

Configure the required credentials:

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | LLM provider credential |
| `COPILOT_API_KEY` | Research API authentication |
| `VECTOR_STORE_DIR` | Optional vector store path |
| `HF_HOME` | Optional embedding model cache path |

Generate an application API key:

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Store the generated key in `.env`.
Never commit credentials to version control.

The research endpoints require an initialized vector store.
The current retrieval corpus contains Apple's indexed 10-K.

### Run the Application

```bash
uv run uvicorn financial_research_copilot.api.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --env-file .env
```

Open the interactive API documentation at:

http://127.0.0.1:8000/docs

## API Reference

| Method | Endpoint | Authentication | Description |
|---|---|---|---|
| GET | `/health` | No | Application liveness |
| GET | `/ready` | No | Runtime readiness |
| POST | `/v1/rag` | Yes | Evidence-grounded research |
| POST | `/v1/agent` | Yes | Multi-step financial reasoning |
| GET | `/docs` | No | Interactive API documentation |

### Example: Financial Research Agent

Load the application API key into a temporary shell variable:

```bash
COPILOT_KEY=$(uv run python -c 'from dotenv import dotenv_values; print(dotenv_values(".env")["COPILOT_API_KEY"].strip())')
```

```bash
curl -X POST http://127.0.0.1:8000/v1/agent \
    -H "Content-Type: application/json" \
    -H "X-API-Key: $COPILOT_KEY" \
    -d '{
        "question": "What was the relative percentage change in Apple total gross margin percentage from FY2025 to FY2026? Use the calculator.",
        "max_iterations": 5,
        "max_tool_calls": 10
    }'
```

```bash
unset COPILOT_KEY
```

Observed result:

- FY2025 gross margin: 46.9%
- FY2026 gross margin: 48.8%
- Relative increase: 4.05%
- Percentage-point increase: 1.9 pp
- Tool execution: semantic search followed by calculator
- Source: Apple FY2026 Form 10-K

## Financial Research Tools

| Tool | Description |
|---|---|
| `search_filings` | Retrieves relevant financial document passages |
| `calculate_percentage_change` | Performs validated relative change calculations |
| `get_latest_filing` | Retrieves SEC filing metadata |

The tools are available through both the internal agent
registry and a standalone MCP server.

Run the MCP server:

```bash
uv run python -m financial_research_copilot.mcp_server.server
```

## Reliability and Security

- Structured API contracts and centralized exception handling.
- Schema-level and business-level tool input validation.
- Bounded LLM retries with exponential backoff and jitter.
- Citation validation and insufficient-evidence detection.
- Configurable agent iteration and tool-call limits.
- Retrieval context budgeting.
- Latency, token usage, and estimated cost logging.
- API key authentication using constant-time comparison.
- Shared concurrency limit of two research requests per process.
- Independent liveness and readiness endpoints.

The readiness endpoint verifies resource availability and
credential configuration, rather than external provider
connectivity or credential validity.

## Observability and Reliability

- Request-level tracing with hierarchical execution spans
- HTTP trace ID correlation across API, agent, tool and LLM operations
- Retry-aware LLM telemetry and token usage tracking
- Persistent JSONL trace storage with asynchronous file offloading
- Operational analytics including success rates and P50/P95/P99 latency
- Concurrent request isolation and failure-tolerant instrumentation


## Evaluation and Performance

### Research Quality

| Component | Metric | Observed Result |
|---|---|---:|
| Retrieval | Indexed chunks | 305 |
| Retrieval | Precision@3 | 77.8% |
| Retrieval | MRR@3 | 0.833 |
| Retrieval | Exact duplicate groups | 0 |
| RAG | Citation coverage | 80% |
| RAG | Citation precision | 100% |
| RAG | Grounding score | 96% |
| RAG | Abstention accuracy | 100% |
| Agent | Behavioral pass rate | 6/6 |
| MCP | Integration scenarios passed | 7/7 |

### Engineering Performance

| Metric | Observed Result |
|---|---:|
| Automated regression tests | 816 passed |
| Local Docker image disk usage | 9.62 GB to 1.68 GB |
| Docker image size reduction | 82.5% |
| Agent evaluation token reduction | 5.3% |
| MCP cold semantic search | 761.91 ms |
| MCP warm semantic search | 29.42 ms |

CPU-specific dependency management and Docker build caching
substantially reduced the container footprint.

Prompt refinement and context budgeting were associated with
lower aggregate agent token consumption while maintaining
the observed behavioral pass rate.

These results were obtained from small, domain-specific
evaluation datasets and individual experiments. They are
not statistically robust production benchmarks.

## Cloud Deployment

Version 0.1.2 was deployed and validated on AWS EC2 using
a CPU-optimized Docker image.

| Infrastructure | Configuration |
|---|---|
| Instance | AWS EC2 t3.small |
| Operating system | Ubuntu 24.04 LTS |
| Compute | 2 vCPUs, 2 GiB RAM |
| Storage | 20 GiB gp3 |
| Swap | 2 GiB |
| Access | Private SSH tunnel |
| Model cache | Persistent Docker volume |
| Vector store | Read-only bind mount |

### Live Deployment Validation

| Metric | Result |
|---|---:|
| Liveness and readiness | HTTP 200 |
| Missing or invalid API key | HTTP 401 |
| Authenticated RAG | HTTP 200 |
| Authenticated agent | HTTP 200 |
| RAG first-request latency | 5.563 s |
| Agent latency | 3.445 s |
| Agent tool success | 2/2 |
| Post-request container memory | 518.9 MiB |
| Container restarts | 0 |
| OOM termination | False |

The application is bound to the host loopback interface
and accessed through an SSH tunnel rather than a publicly
exposed application port.

The reported measurements represent smoke-test observations,
not sustained load-test results.

## Development

Run linting, formatting checks, and automated tests:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Run evaluation experiments:

```bash
uv run python -m experiments.rag_eval_runner
uv run python -m experiments.agent_eval_runner
uv run python -m experiments.mcp_experiment
```

GitHub Actions automatically runs code quality checks
and automated tests on pushes and pull requests.

## Current Limitations

- Semantic retrieval currently covers a single indexed Apple 10-K.
- Filing ingestion and vector store updates are manual.
- Agent tool execution is sequential.
- MCP integration currently uses local stdio transport.
- The agent does not yet execute tools through MCP.
- Authentication uses a shared key rather than per-user identity.
- Concurrency protection is process-local.
- No end-to-end execution deadline or cost budget.
- No persistent request-level tracing.
- No sustained load testing or multi-tenant deployment.
- Evaluation datasets remain limited in size and coverage.

## Roadmap

### Phase 1 — Research System and Deployment

- [x] SEC filing ingestion and document processing
- [x] Semantic retrieval and persistent vector store
- [x] Citation-grounded RAG
- [x] Multi-step financial research agent
- [x] MCP server and client
- [x] Evaluation frameworks
- [x] REST API and integration testing
- [x] CPU-optimized Docker deployment
- [x] AWS cloud deployment
- [x] Authentication and concurrency safeguards

### Phase 2 — Production Engineering

- [ ] Persistent request and agent execution tracing
- [ ] Request-level latency, token usage, and cost tracking
- [ ] MCP-based agent tool discovery and execution
- [ ] Connection recovery and execution deadlines
- [ ] Database-backed resource and metadata management
- [ ] Expanded evaluation datasets and CI evaluation checks
- [ ] Reproducible benchmarks and concurrent load testing

### Phase 3 — Capability Expansion

- [ ] Multi-company and multi-filing retrieval
- [ ] Automated filing ingestion and background processing
- [ ] Financial data normalization and provenance
- [ ] Hybrid retrieval and reranking
- [ ] Parallel execution of independent tools
- [ ] Remote MCP transport and authentication
- [ ] Interactive financial research interface

## Disclaimer

This project is intended for educational and research purposes.
It does not provide investment advice.