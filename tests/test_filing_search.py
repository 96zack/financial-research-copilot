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
