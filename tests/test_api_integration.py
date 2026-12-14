import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from financial_research_copilot.api.main import app
from financial_research_copilot.exceptions import RetrievalError
from financial_research_copilot.generation import llm_client
from financial_research_copilot.tools import filing_search
from tests.factories import (
    make_authentication_error,
    make_chunk,
    make_structured_llm_response,
)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", "test-key")

    with TestClient(
        app,
        headers={"X-API-Key": "test-key"},
    ) as test_client:
        yield test_client


@pytest.fixture
def retrieval_resources(monkeypatch):
    chunks = [
        make_chunk("doc-3", "Apple supply chain risks."),
        make_chunk("doc-1", "Apple revenue was $478.8 billion."),
        make_chunk("doc-2", "Apple gross margin was 48.8%."),
    ]

    embeddings = [
        [0.0, 1.0],
        [1.0, 0.0],
        [0.8, 0.6],
    ]

    model = Mock()
    model.encode.return_value = np.array([1.0, 0.0])

    loader = Mock(return_value=(model, embeddings, chunks))

    monkeypatch.setattr(
        filing_search,
        "load_search_resources",
        loader,
    )

    return loader


@pytest.fixture
def mock_openai_client(monkeypatch):
    sdk_client = Mock()

    monkeypatch.setattr(
        llm_client,
        "create_openai_client",
        Mock(return_value=sdk_client),
    )

    return sdk_client


def test_rag_full_pipeline(
    client,
    retrieval_resources,
    mock_openai_client,
):
    mock_openai_client.responses.parse.return_value = make_structured_llm_response(
        answer="Apple revenue was $478.8 billion. [Source 1]",
        cited_sources=[1],
    )

    response = client.post(
        "/v1/rag",
        json={
            "question": "What was Apple's revenue?",
            "k": 2,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["answer"] == ("Apple revenue was $478.8 billion. [Source 1]")
    assert body["citations_valid"] is True
    assert body["insufficient_evidence"] is False
    assert body["cited_sources"] == [1]

    assert len(body["sources"]) == 2

    assert [source["chunk_id"] for source in body["sources"]] == ["doc-1", "doc-2"]

    assert [source["source_number"] for source in body["sources"]] == [1, 2]

    retrieval_resources.assert_called_once()
    mock_openai_client.responses.parse.assert_called_once()


def test_rag_context_matches_retrieval(
    client,
    retrieval_resources,
    mock_openai_client,
):
    mock_openai_client.responses.parse.return_value = make_structured_llm_response(
        answer="Apple revenue was $478.8 billion. [Source 1]",
        cited_sources=[1],
    )

    response = client.post(
        "/v1/rag",
        json={
            "question": "What was Apple's revenue?",
            "k": 2,
        },
    )

    assert response.status_code == 200

    request_kwargs = mock_openai_client.responses.parse.call_args.kwargs

    llm_input = request_kwargs["input"]

    assert "[Source 1]" in llm_input
    assert "[Source 2]" in llm_input
    assert "[Source 3]" not in llm_input

    assert "Apple revenue was $478.8 billion." in llm_input
    assert "Apple gross margin was 48.8%." in llm_input
    assert "Apple supply chain risks." not in llm_input

    assert "What was Apple's revenue?" in llm_input


@pytest.mark.parametrize(
    "answer,cited_sources,expected_validity",
    [
        ("Revenue increased. [Source 1]", [1], True),
        ("Revenue increased. [Source 2]", [2], True),
        ("Revenue increased. [Source 3]", [3], False),
        ("Revenue increased. [Source 1]", [2], False),
        ("Revenue increased. [Source 1]", [], False),
        ("Revenue increased.", [1], False),
    ],
)
def test_rag_citation_validation(
    client,
    retrieval_resources,
    mock_openai_client,
    answer,
    cited_sources,
    expected_validity,
):
    mock_openai_client.responses.parse.return_value = make_structured_llm_response(
        answer=answer,
        cited_sources=cited_sources,
    )

    response = client.post(
        "/v1/rag",
        json={
            "question": "Research Apple revenue",
            "k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["citations_valid"] is expected_validity


def test_rag_insufficient_evidence(
    client,
    retrieval_resources,
    mock_openai_client,
):
    mock_openai_client.responses.parse.return_value = make_structured_llm_response(
        answer="The provided sources do not contain this information.",
        cited_sources=[],
        insufficient_evidence=True,
    )

    response = client.post(
        "/v1/rag",
        json={
            "question": "What will Apple's revenue be in 2030?",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["insufficient_evidence"] is True
    assert body["citations_valid"] is True
    assert body["cited_sources"] == []


def test_rag_retrieval_failure(
    client,
    retrieval_resources,
    mock_openai_client,
):
    retrieval_resources.side_effect = RetrievalError("Internal vector store path")

    response = client.post(
        "/v1/rag",
        json={"question": "Research Apple"},
    )

    assert response.status_code == 503
    assert response.json()["error_code"] == ("retrieval_unavailable")

    assert "Internal vector store path" not in response.text

    mock_openai_client.responses.parse.assert_not_called()


def test_rag_provider_authentication_failure(
    client,
    retrieval_resources,
    mock_openai_client,
):
    mock_openai_client.responses.parse.side_effect = make_authentication_error()

    response = client.post(
        "/v1/rag",
        json={"question": "Research Apple"},
    )

    assert response.status_code == 502
    assert response.json()["error_code"] == ("llm_request_failed")

    mock_openai_client.responses.parse.assert_called_once()


def test_rag_invalid_provider_response(
    client,
    retrieval_resources,
    mock_openai_client,
):
    provider_response = make_structured_llm_response(
        answer="Placeholder",
        cited_sources=[],
    )

    provider_response.output_parsed = None

    mock_openai_client.responses.parse.return_value = provider_response

    response = client.post(
        "/v1/rag",
        json={"question": "Research Apple"},
    )

    assert response.status_code == 502
    assert response.json()["error_code"] == ("invalid_llm_response")


def make_agent_text_response(answer):
    return SimpleNamespace(
        id="response-final",
        status="completed",
        output=[],
        output_text=answer,
        usage=None,
    )


def make_agent_tool_response(name, arguments):
    return SimpleNamespace(
        id="response-tool",
        status="completed",
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="call-1",
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
        output_text="",
        usage=None,
    )


def test_agent_direct_answer(
    client,
    mock_openai_client,
):
    mock_openai_client.responses.create.return_value = make_agent_text_response(
        "Gross margin measures gross profit relative to revenue."
    )

    response = client.post(
        "/v1/agent",
        json={"question": "What is gross margin?"},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["answer"] == ("Gross margin measures gross profit relative to revenue.")
    assert body["iterations"] == 0
    assert body["tool_calls"] == 0
    assert body["tool_results"] == []

    mock_openai_client.responses.create.assert_called_once()


def test_agent_calculator_pipeline(
    client,
    mock_openai_client,
):
    mock_openai_client.responses.create.side_effect = [
        make_agent_tool_response(
            "calculate_percentage_change",
            {"old_value": 100, "new_value": 120},
        ),
        make_agent_text_response("The percentage increase was 20%."),
    ]

    response = client.post(
        "/v1/agent",
        json={"question": "Calculate the percentage increase from 100 to 120."},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["answer"] == "The percentage increase was 20%."
    assert body["iterations"] == 1
    assert body["tool_calls"] == 1

    result = body["tool_results"][0]

    assert result["name"] == "calculate_percentage_change"
    assert result["success"] is True
    assert result["output"] == pytest.approx(20.0)
    assert result["error_type"] is None

    assert mock_openai_client.responses.create.call_count == 2


def test_agent_continuation_payload(
    client,
    mock_openai_client,
):
    mock_openai_client.responses.create.side_effect = [
        make_agent_tool_response(
            "calculate_percentage_change",
            {"old_value": 100, "new_value": 120},
        ),
        make_agent_text_response("The increase was 20%."),
    ]

    response = client.post(
        "/v1/agent",
        json={"question": "Calculate growth from 100 to 120."},
    )

    assert response.status_code == 200

    continuation = mock_openai_client.responses.create.call_args_list[1].kwargs

    assert continuation["previous_response_id"] == "response-tool"

    tool_output = continuation["input"][0]

    assert tool_output["type"] == "function_call_output"
    assert tool_output["call_id"] == "call-1"

    payload = json.loads(tool_output["output"])

    assert payload["success"] is True
    assert payload["output"] == pytest.approx(20.0)


def test_agent_retrieval_pipeline(
    client,
    retrieval_resources,
    mock_openai_client,
):
    mock_openai_client.responses.create.side_effect = [
        make_agent_tool_response(
            "search_filings",
            {"query": "Apple revenue", "k": 2},
        ),
        make_agent_text_response("Apple revenue was $478.8 billion."),
    ]

    response = client.post(
        "/v1/agent",
        json={"question": "Research Apple revenue."},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["iterations"] == 1
    assert body["tool_calls"] == 1

    result = body["tool_results"][0]

    assert result["name"] == "search_filings"
    assert result["success"] is True

    assert [chunk["chunk_id"] for chunk in result["output"]] == ["doc-1", "doc-2"]

    retrieval_resources.assert_called_once()


def test_agent_tool_failure_recovery(
    client,
    mock_openai_client,
):
    mock_openai_client.responses.create.side_effect = [
        make_agent_tool_response(
            "calculate_percentage_change",
            {"old_value": 0, "new_value": 100},
        ),
        make_agent_text_response("Percentage change from zero is undefined."),
    ]

    response = client.post(
        "/v1/agent",
        json={"question": "Calculate growth from zero to 100."},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["iterations"] == 1
    assert body["tool_calls"] == 1

    result = body["tool_results"][0]

    assert result["success"] is False
    assert result["error_type"] == "InvalidInputError"
    assert result["error_message"] == "Tool execution failed."

    assert mock_openai_client.responses.create.call_count == 2


@pytest.mark.parametrize(
    "limits",
    [
        {"max_iterations": 0},
        {"max_tool_calls": 0},
    ],
)
def test_agent_execution_limit_pipeline(
    client,
    mock_openai_client,
    limits,
):
    mock_openai_client.responses.create.return_value = make_agent_tool_response(
        "calculate_percentage_change",
        {"old_value": 100, "new_value": 120},
    )

    response = client.post(
        "/v1/agent",
        json={
            "question": "Calculate percentage growth.",
            **limits,
        },
    )

    assert response.status_code == 422
    assert response.json()["error_code"] == ("agent_execution_limit")

    mock_openai_client.responses.create.assert_called_once()


def test_agent_provider_failure(
    client,
    mock_openai_client,
):
    mock_openai_client.responses.create.side_effect = make_authentication_error()

    response = client.post(
        "/v1/agent",
        json={"question": "Research Apple."},
    )

    assert response.status_code == 502
    assert response.json()["error_code"] == ("llm_request_failed")

    mock_openai_client.responses.create.assert_called_once()
