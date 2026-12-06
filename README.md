## Financial Research Agent

The Financial Research Agent extends the retrieval-augmented generation pipeline with LLM-driven tool selection and multi-step execution.

### Supported Tools

| Tool | Description |
|---|---|
| `calculate_percentage_change` | Calculates relative percentage changes with numerical input validation. |
| `search_filings` | Retrieves relevant financial information from the locally indexed Apple 10-K. |
| `get_latest_filing` | Retrieves the latest SEC filing metadata for a specified company and filing type. |

### Agent Execution

The agent follows an iterative execution loop:

1. Submit the user question and available tool schemas to the LLM.
2. Extract and validate requested tool calls.
3. Execute tools and serialize their results.
4. Return tool results to the LLM for further reasoning.
5. Repeat until a final answer is generated or an execution limit is reached.

### Reliability Safeguards

- Schema-based and business-level input validation.
- Configurable iteration and tool-call limits.
- Structured tool execution errors.
- Retrieval context budgeting.
- Evidence-grounded financial reasoning instructions.
- LLM request retries, latency logging and token usage monitoring.

## Reliability and Observability

The Financial Research Copilot implements several reliability mechanisms for LLM-powered financial research:

- Configurable request timeouts and bounded retries.
- Exponential backoff with jitter for transient API failures.
- Non-retryable error detection, including authentication and insufficient quota errors.
- Application-specific exception hierarchy and response validation.
- Optional strict citation validation.
- Structured logging for request latency, token usage, and estimated API costs.
- Evaluation-level fault isolation for known application exceptions.
- Separate reporting of execution reliability and answer quality.

## Model Context Protocol (MCP)

The project exposes its financial research tools through a
Model Context Protocol (MCP) server, enabling external AI
applications to discover and execute tools through a
standardized interface.

### Architecture

- **MCP Server:** Registers financial research tools using
  FastMCP and automatically generates tool schemas.
- **MCP Client:** Establishes asynchronous connections,
  discovers available tools and executes tool requests.
- **Transport:** Uses stdio for local client-server communication.
- **Shared Business Logic:** Reuses the underlying financial
  research functions without duplicating implementations.

### Key Features

- Automatic tool discovery and schema generation.
- Schema-level and business-level input validation.
- Asynchronous session lifecycle management.
- Persistent sessions supporting multiple tool calls.
- Cached embedding models and retrieval resources.
- Structured tool responses and error reporting.
- Tool-level fault isolation.

### Run the MCP Server

```bash
uv run python -m financial_research_copilot.mcp_server.server
```

### Run the MCP Client

```bash
uv run python -m financial_research_copilot.mcp_server.client
```

### Persistent Session Example

```python
import asyncio

from financial_research_copilot.mcp_server.client import (
    open_mcp_session,
)


async def main():
    async with open_mcp_session() as session:
        tools = await session.list_tools()

        result = await session.call_tool(
            "calculate_percentage_change",
            arguments={
                "old_value": 100,
                "new_value": 120,
            },
        )

        print(result.structuredContent)


asyncio.run(main())
```

### End-to-End Experiment

```bash
uv run python -m experiments.mcp_experiment
```

The experiment validates tool discovery, financial calculations,
SEC metadata retrieval, semantic search, input validation,
resource reuse and recovery after tool-level failures.

## Evaluation and Performance

The project includes evaluation frameworks for retrieval quality,
RAG response quality, agent behavior and MCP integration.

### Retrieval Evaluation

| Metric | Result |
|---|---:|
| Indexed document chunks | 305 |
| Precision@3 | 0.778 |
| MRR@3 | 0.833 |
| Exact duplicate chunk groups | 0 |

The retrieval pipeline was evaluated using financial research
questions with manually identified relevant document chunks.

### RAG Evaluation

| Metric | Result |
|---|---:|
| Evaluation cases | 5 |
| Execution success rate | 100% |
| Citation coverage | 80% |
| Citation precision | 100% |
| Grounding score | 96% |
| Abstention accuracy | 100% |

The evaluation framework measures citation validity, claim
grounding and the ability to abstain when available evidence
is insufficient.

### Agent Evaluation

The agent evaluation framework measures tool selection,
execution sequence, failure handling, redundant tool calls
and execution latency.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Evaluation cases | 6 | 6 |
| Behavioral pass rate | 100% | 100% |
| Total LLM tokens | 15,942 | 15,102 |
| Mean latency | 4.13 s | 4.47 s |
| Mean execution rounds | 1.00 | 1.33 |
| Mean excess tool calls | 0.00 | 0.17 |

Prompt refinement and retrieval context budgeting reduced
aggregate token consumption by approximately 5.3% while
maintaining the behavioral pass rate.

The optimized agent consumed more execution rounds and
experienced slightly higher average latency, demonstrating
the trade-off between retrieval strategy, context consumption
and execution efficiency.

### MCP Performance

| Operation | Observed Latency |
|---|---:|
| Server initialization | 2,511.49 ms |
| Calculator | 2.57 ms |
| SEC metadata retrieval | 127.66 ms |
| Cold semantic search | 761.91 ms |
| Warm semantic search | 29.42 ms |

Persistent MCP sessions enabled reuse of initialized embedding
models and retrieval resources. The warm search was approximately
25.9 times faster than the cold search in the observed experiment.

All seven MCP integration scenarios behaved as expected,
including schema validation, business validation and successful
execution following tool-level failures.

### Evaluation Commands

```bash
uv run python -m experiments.rag_eval_runner
uv run python -m experiments.agent_eval_runner
uv run python -m experiments.mcp_experiment
```

### Evaluation Limitations

- Evaluation datasets are small and domain-specific.
- Retrieval currently focuses on a single indexed Apple 10-K.
- LLM-based grounding evaluation may introduce evaluator bias.
- Agent behavioral metrics do not guarantee factual correctness.
- Performance measurements represent individual experimental runs
  rather than statistically robust benchmarks.
- Prompt refinement and context budgeting were introduced together,
  preventing independent attribution of their effects.
- Cold and warm MCP searches used different queries.

### Current Scope

The MCP server and client currently operate independently
of the LLM agent. Both interfaces share the same underlying
financial research tools.

Future development will integrate MCP-based tool discovery
and execution into the agent orchestration layer.
### Evaluation Results

The latest evaluation was conducted on five financial research questions using Apple's cached 10-K filings and top-3 semantic retrieval.

| Metric | Result |
|---|---:|
| Execution success rate | 100% |
| Citation coverage | 80% |
| Citation precision | 100% |
| Grounding score | 96% |
| Abstention accuracy | 100% |
| Citation validity rate | 100% |

These results represent a small evaluation dataset and should not be interpreted as general production performance.

## Known Limitations

- Semantic retrieval currently supports a single indexed Apple 10-K.
- Filing ingestion and vector store updates are performed manually.
- Agent tool execution is sequential rather than parallel.
- Agent execution limits control iteration and tool-call counts,
  but do not enforce end-to-end time or token budgets.
- MCP sessions support local stdio transport only.
- The LLM agent currently uses an internal tool registry rather
  than MCP-based tool discovery and execution.
- Observability is primarily logging-based, without persistent
  request-level tracing.
- Evaluation datasets remain limited in size and coverage.

## Development Roadmap

### Phase 1 — Deployment and API Integration

- [ ] Expose RAG and agent functionality through FastAPI.
- [ ] Define structured API request and response models.
- [ ] Implement API-level error handling and integration tests.
- [ ] Containerize the application using Docker.
- [ ] Configure environment variables and secret management.
- [ ] Implement health checks and request-level safeguards.
- [ ] Deploy the application to a cloud environment.

### Phase 2 — Production Engineering

- [ ] Implement persistent agent execution tracing.
- [ ] Track request-level latency, token usage and estimated cost.
- [ ] Integrate MCP-based tool discovery and execution into the agent.
- [ ] Implement connection timeouts and session recovery.
- [ ] Expand agent and RAG evaluation datasets.
- [ ] Establish reproducible performance benchmarks.
- [ ] Integrate deterministic evaluation checks into CI.

### Phase 3 — Capability Expansion

- [ ] Support multiple companies and filing types.
- [ ] Automate filing ingestion and vector store updates.
- [ ] Introduce parallel execution of independent tool calls.
- [ ] Support remote MCP transport and authentication.
- [ ] Explore hybrid retrieval and reranking.
- [ ] Develop an interactive research interface.

### Run Evaluation

`uv run python -m experiments.rag_eval_runner`

Evaluation reports are saved locally to `data/evaluation/rag_eval_reliability.json`, including successful results, failure records, model configuration, and aggregate metrics.

### Week 4 — Semantic Retrieval

Implemented a semantic retrieval pipeline for SEC filings using Sentence Transformers (`all-MiniLM-L6-v2`), cosine similarity, top-K ranking, and a persistent vector store.

**Retrieval quality improvements**
- Added exact-text chunk deduplication, reducing the Apple 10-K corpus from 311 to 305 chunks and eliminating six redundant chunks.
- Introduced sentence-aware splitting for oversized paragraphs to reduce mid-word fragmentation.
- Built retrieval evaluation utilities for Precision@K, Recall@K, reciprocal rank, and mean reciprocal rank.

**Evaluation findings**
- Mean Precision@3 changed from 0.889 to 0.778.
- MRR@3 changed from 1.000 to 0.833.
- Exact duplicate count fell from six to zero.
- AI-risk retrieval remained strong, while gross-margin retrieval revealed that short, semantically similar passages can outrank more informative evidence.

**Limitations and next steps**

Evaluation used three manually labeled questions and top-10 candidate pools. Results are preliminary and do not establish general retrieval performance. Future improvements will investigate chunk context, reranking, and a larger fixed relevance benchmark.

# Financial Research Copilot

A Python-based financial research assistant designed to help users
analyze SEC filings and answer questions about public companies.

> Status: Early development. The current application provides a
> FastAPI foundation with a mock question-answering endpoint.

## Project Goals

The planned application will:

- Retrieve and process SEC 10-K and 10-Q filings.
- Split financial documents into searchable chunks.
- Generate embeddings and retrieve relevant passages.
- Answer financial questions using an LLM.
- Provide citations to source documents.
- Evaluate retrieval and answer quality.

## Tech Stack

- Python 3.11
- FastAPI and Pydantic
- uv for dependency management
- pytest for automated testing
- Ruff for linting and formatting
- GitHub Actions for continuous integration

## Getting Started

### Prerequisites

Install Python 3.11 and uv.

### Installation

Clone the repository:

```bash
git clone https://github.com/96zack/financial-research-copilot.git
cd financial-research-copilot
```

Install dependencies:

```bash
uv sync --frozen
```

### Run the API

```bash
uv run uvicorn financial_research_copilot.api.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

## API Endpoints

### GET /health

Health check endpoint.

Example response:

```json
{
  "status": "ok"
}
```

### POST /ask

Accepts a financial question and returns a mock answer.

Example request:

```json
{
  "question": "What was Apple's revenue?"
}
```

Example response:

```json
{
  "answer": "Mock answer for: What was Apple's revenue?",
  "sources": []
}
```

The endpoint currently returns mock responses. Document retrieval
and LLM integration are planned for later development.

## Development

Run linting:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

Run tests:

```bash
uv run pytest -v
```

## Continuous Integration

GitHub Actions automatically runs linting, formatting checks,
and automated tests on pushes and pull requests.

## Roadmap

- [x] FastAPI application setup
- [x] Pydantic request and response schemas
- [x] Automated API tests
- [x] Ruff linting and formatting
- [x] GitHub Actions CI
- [ ] SEC filing ingestion
- [ ] Document chunking
- [ ] Embeddings and vector search
- [ ] Retrieval-augmented generation
- [ ] Evaluation framework
- [ ] Deployment

## Disclaimer

This project is for educational and research purposes.
It does not provide investment advice.

