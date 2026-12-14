from unittest.mock import Mock

import pytest

from financial_research_copilot.api.schemas import RAGResponse
from financial_research_copilot.exceptions import (
    LLMRequestError,
    RetrievalError,
)
from financial_research_copilot.services import rag_service
from tests.factories import make_chunk


@pytest.fixture
def mock_rag_pipeline(monkeypatch):
    chunks = [
        make_chunk("chunk-001", "Gross margin was 48.8%."),
        make_chunk("chunk-002", "Services margin was 76.2%."),
    ]

    retrieve = Mock(
        return_value=[
            (chunks[0], 0.95),
            (chunks[1], 0.85),
        ]
    )

    structured_answer = Mock()
    structured_answer.result.answer = "Gross margin was 48.8%. [Source 1]"
    structured_answer.result.cited_sources = [1]
    structured_answer.result.insufficient_evidence = False
    structured_answer.citations_valid = True

    structured_answer.sources = [
        Mock(
            source_number=index,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]

    generate = Mock(return_value=structured_answer)

    monkeypatch.setattr(rag_service, "retrieve_chunks", retrieve)
    monkeypatch.setattr(
        rag_service,
        "answer_question_structured",
        generate,
    )

    return chunks, retrieve, generate, structured_answer


def test_rag_service_returns_api_response(mock_rag_pipeline):
    response = rag_service.run_rag_service("Apple gross margin")

    assert isinstance(response, RAGResponse)


def test_rag_service_forwards_retrieval_arguments(mock_rag_pipeline):
    _, retrieve, _, _ = mock_rag_pipeline

    rag_service.run_rag_service("Apple gross margin", k=5)

    retrieve.assert_called_once_with("Apple gross margin", 5)


def test_rag_service_passes_document_chunks(mock_rag_pipeline):
    chunks, _, generate, _ = mock_rag_pipeline

    rag_service.run_rag_service("Apple gross margin")

    generate.assert_called_once_with(
        "Apple gross margin",
        chunks,
    )


def test_rag_service_maps_answer(mock_rag_pipeline):
    response = rag_service.run_rag_service("Apple gross margin")

    assert response.answer == "Gross margin was 48.8%. [Source 1]"
    assert response.cited_sources == [1]
    assert response.citations_valid is True
    assert response.insufficient_evidence is False


def test_rag_service_preserves_source_order(mock_rag_pipeline):
    chunks, _, _, _ = mock_rag_pipeline

    response = rag_service.run_rag_service("Apple gross margin")

    assert len(response.sources) == 2

    for index, (source, chunk) in enumerate(
        zip(response.sources, chunks),
        start=1,
    ):
        assert source.source_number == index
        assert source.chunk_id == chunk.chunk_id
        assert source.text == chunk.text


@pytest.mark.parametrize(
    "citations_valid,insufficient_evidence",
    [
        (True, False),
        (False, False),
        (True, True),
        (False, True),
    ],
)
def test_rag_service_preserves_response_flags(
    mock_rag_pipeline,
    citations_valid,
    insufficient_evidence,
):
    _, _, _, structured_answer = mock_rag_pipeline

    structured_answer.citations_valid = citations_valid
    structured_answer.result.insufficient_evidence = insufficient_evidence

    response = rag_service.run_rag_service("Apple gross margin")

    assert response.citations_valid is citations_valid
    assert response.insufficient_evidence is insufficient_evidence


def test_rag_service_propagates_retrieval_error(mock_rag_pipeline):
    _, retrieve, generate, _ = mock_rag_pipeline

    retrieve.side_effect = RetrievalError("Vector store unavailable")

    with pytest.raises(RetrievalError):
        rag_service.run_rag_service("Apple gross margin")

    generate.assert_not_called()


def test_rag_service_propagates_llm_error(mock_rag_pipeline):
    _, _, generate, _ = mock_rag_pipeline

    generate.side_effect = LLMRequestError("LLM request failed")

    with pytest.raises(LLMRequestError):
        rag_service.run_rag_service("Apple gross margin")


def test_rag_service_delegates_empty_retrieval(mock_rag_pipeline):
    _, retrieve, generate, _ = mock_rag_pipeline

    retrieve.return_value = []
    generate.side_effect = RetrievalError("No retrieved chunks")

    with pytest.raises(RetrievalError):
        rag_service.run_rag_service("Apple gross margin")

    generate.assert_called_once_with("Apple gross margin", [])
