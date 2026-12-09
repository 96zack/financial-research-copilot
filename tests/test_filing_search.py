import json
from unittest.mock import Mock

import numpy as np
import pytest

from financial_research_copilot.exceptions import (
    InvalidInputError,
    RetrievalError,
)
from financial_research_copilot.tools import filing_search
from tests.factories import make_chunk


@pytest.fixture(autouse=True)
def clear_search_cache():
    filing_search.load_search_resources.cache_clear()
    yield
    filing_search.load_search_resources.cache_clear()


@pytest.fixture
def mock_resources(monkeypatch):
    model = Mock()
    model.encode.return_value = np.array([1.0, 0.0])

    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    chunks = [
        make_chunk("chunk-1", "Apple gross margin discussion."),
        make_chunk("chunk-2", "Apple operating expenses."),
    ]

    loader = Mock(return_value=(model, embeddings, chunks))

    monkeypatch.setattr(
        filing_search,
        "load_search_resources",
        loader,
    )

    return model, loader


def test_search_filings(mock_resources):
    model, loader = mock_resources

    results = filing_search.search_filings(
        query="gross margin",
        k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[0]["company_name"] == "Apple Inc."
    assert results[0]["form"] == "10-K"
    assert results[0]["text"] == "Apple gross margin discussion."

    assert results[1]["chunk_id"] == "chunk-2"
    assert results[1]["score"] == pytest.approx(0.0)

    loader.assert_called_once_with()
    model.encode.assert_called_once_with(
        "gross margin",
        show_progress_bar=False,
    )

    json.dumps(results, allow_nan=False)


@pytest.mark.parametrize(
    "query,k",
    [
        ("", 3),
        ("   ", 3),
        ("gross margin", 0),
        ("gross margin", -1),
        ("gross margin", 11),
    ],
)
def test_invalid_search_inputs(
    query,
    k,
    mock_resources,
):
    _, loader = mock_resources

    with pytest.raises(InvalidInputError):
        filing_search.search_filings(query, k)

    loader.assert_not_called()


def test_missing_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(
        filing_search,
        "VECTOR_STORE_DIR",
        tmp_path,
    )

    with pytest.raises(RetrievalError):
        filing_search.load_search_resources()


def test_search_resources_are_cached(
    monkeypatch,
    tmp_path,
):
    (tmp_path / "manifest.json").write_text("{}")

    store = Mock()
    store.directory = str(tmp_path)
    store.load.return_value = (
        np.array([[1.0, 0.0]]),
        [make_chunk("chunk-1", "Test filing")],
    )

    store_factory = Mock(return_value=store)
    model_factory = Mock()

    monkeypatch.setattr(
        filing_search,
        "VECTOR_STORE_DIR",
        tmp_path,
    )
    monkeypatch.setattr(
        filing_search,
        "VectorStore",
        store_factory,
    )
    monkeypatch.setattr(
        filing_search,
        "SentenceTransformer",
        model_factory,
    )

    first = filing_search.load_search_resources()
    second = filing_search.load_search_resources()

    assert first is second
    assert first[1] == [[1.0, 0.0]]

    store_factory.assert_called_once()
    store.load.assert_called_once_with(filing_search.EMBEDDING_MODEL)
    model_factory.assert_called_once_with(
        filing_search.EMBEDDING_MODEL,
        device="cpu",
    )


def test_retrieve_chunks_preserves_ranking(monkeypatch):
    chunks = [
        make_chunk("chunk-001", "First document"),
        make_chunk("chunk-002", "Second document"),
        make_chunk("chunk-003", "Third document"),
    ]

    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
    ]

    model = Mock()
    model.encode.return_value.tolist.return_value = [0.0, 1.0]

    monkeypatch.setattr(
        filing_search,
        "load_search_resources",
        lambda: (model, embeddings, chunks),
    )

    search = Mock(return_value=[(1, 0.95), (2, 0.80)])

    monkeypatch.setattr(
        filing_search,
        "top_k_search",
        search,
    )

    results = filing_search.retrieve_chunks("Apple revenue", k=2)

    assert results == [
        (chunks[1], 0.95),
        (chunks[2], 0.80),
    ]

    assert results[0][0] is chunks[1]
    assert results[1][0] is chunks[2]

    model.encode.assert_called_once_with(
        "Apple revenue",
        show_progress_bar=False,
    )

    search.assert_called_once_with(
        query_vector=[0.0, 1.0],
        document_vectors=embeddings,
        k=2,
    )


@pytest.mark.parametrize(
    "query,k",
    [
        ("", 3),
        ("   ", 3),
        ("Apple revenue", 0),
        ("Apple revenue", 11),
    ],
)
def test_retrieve_chunks_rejects_invalid_inputs(
    monkeypatch,
    query,
    k,
):
    loader = Mock()

    monkeypatch.setattr(
        filing_search,
        "load_search_resources",
        loader,
    )

    with pytest.raises(InvalidInputError):
        filing_search.retrieve_chunks(query, k)

    loader.assert_not_called()


def test_search_filings_delegates_to_retrieval(monkeypatch):
    chunk = make_chunk("chunk-001", "Apple revenue increased.")

    retrieve = Mock(return_value=[(chunk, 0.95)])

    monkeypatch.setattr(
        filing_search,
        "retrieve_chunks",
        retrieve,
    )

    results = filing_search.search_filings("Apple revenue", k=2)

    retrieve.assert_called_once_with("Apple revenue", 2)

    assert results == [
        {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "score": 0.95,
            "company_name": chunk.metadata.company_name,
            "form": chunk.metadata.form,
            "filing_date": chunk.metadata.filing_date,
            "source_url": chunk.metadata.source_url,
        }
    ]


def test_search_filings_preserves_empty_results(monkeypatch):
    monkeypatch.setattr(
        filing_search,
        "retrieve_chunks",
        Mock(return_value=[]),
    )

    assert filing_search.search_filings("Apple revenue") == []


def test_search_filings_budget_does_not_modify_chunks(monkeypatch):
    original_text = "a" * 100
    chunk = make_chunk("chunk-001", original_text)

    monkeypatch.setattr(
        filing_search,
        "retrieve_chunks",
        Mock(return_value=[(chunk, 0.95)]),
    )

    monkeypatch.setattr(
        filing_search,
        "MAX_CONTEXT_CHARS",
        20,
    )

    results = filing_search.search_filings("Apple revenue")

    assert results[0]["text"] == "a" * 20
    assert chunk.text == original_text
