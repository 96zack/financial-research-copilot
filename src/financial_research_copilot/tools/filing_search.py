import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from financial_research_copilot.exceptions import (
    InvalidInputError,
    RetrievalError,
)
from financial_research_copilot.models.chunk import DocumentChunk
from financial_research_copilot.retrieval.search import top_k_search
from financial_research_copilot.retrieval.vector_store import VectorStore
from financial_research_copilot.tools.context_budget import (
    apply_context_budget,
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store" / "apple_10k"
MAX_CONTEXT_CHARS = 4000


def get_vector_store_dir() -> Path:
    var = os.getenv("VECTOR_STORE_DIR", default="")
    stripped_result = var.strip()
    if not stripped_result:
        return DEFAULT_VECTOR_STORE_DIR
    return Path(stripped_result)


@lru_cache(maxsize=1)
def load_search_resources() -> tuple[
    SentenceTransformer,
    list[list[float]],
    list[DocumentChunk],
]:
    """Load and cache resources required for filing search."""

    store = VectorStore(str(get_vector_store_dir()))

    if not (Path(store.directory) / "manifest.json").exists():
        raise RetrievalError(f"Vector store manifest not found: {store.directory}")

    document_embeddings, chunks = store.load(EMBEDDING_MODEL)

    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    return model, document_embeddings.tolist(), chunks


def search_filings(
    query: str,
    k: int = 3,
) -> list[dict[str, Any]]:
    """Search indexed SEC filings for relevant excerpts."""

    retrieved_chunks = retrieve_chunks(query, k)
    results: list[dict[str, Any]] = []
    for chunk, score in retrieved_chunks:
        results.append(
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "score": float(score),
                "company_name": chunk.metadata.company_name,
                "form": chunk.metadata.form,
                "filing_date": chunk.metadata.filing_date,
                "source_url": chunk.metadata.source_url,
            }
        )

    return apply_context_budget(results, max_chars=MAX_CONTEXT_CHARS)


def retrieve_chunks(
    query: str,
    k: int = 3,
) -> list[tuple[DocumentChunk, float]]:
    if not query.strip():
        raise InvalidInputError("empty query")
    if not 1 <= k <= 10:
        raise InvalidInputError("k must be between 1 and 10")

    model, embeddings, chunks = load_search_resources()

    query_embedding = model.encode(
        query,
        show_progress_bar=False,
    )

    retrieval_results = top_k_search(
        query_vector=query_embedding.tolist(),
        document_vectors=embeddings,
        k=k,
    )

    results: list[tuple[DocumentChunk, float]] = []
    for index, score in retrieval_results:
        chunk = chunks[index]
        results.append((chunk, score))

    return results
