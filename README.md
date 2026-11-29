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

