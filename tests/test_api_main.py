import logging
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from financial_research_copilot.api import main
from financial_research_copilot.api.schemas import (
    AgentResponse,
    RAGResponse,
    SourceResponse,
    ToolResultResponse,
)
from financial_research_copilot.exceptions import (
    AgentExecutionLimitError,
    CopilotError,
    InvalidInputError,
    LLMRequestError,
    ResponseValidationError,
    RetrievalError,
)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", "test-key")

    with TestClient(
        main.app,
        headers={"X-API-Key": "test-key"},
    ) as test_client:
        yield test_client


def test_health_status_code(client):
    response = client.get("/health")

    assert response.status_code == 200


def test_health_response_body(client):
    response = client.get("/health")

    assert response.json() == {"status": "ok"}


def test_health_content_type(client):
    response = client.get("/health")

    assert response.headers["content-type"] == "application/json"


def test_health_rejects_post(client):
    response = client.post("/health")

    assert response.status_code == 405


def test_unknown_endpoint(client):
    response = client.get("/nonexistent")

    assert response.status_code == 404


def test_openapi_available(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == ("Financial Research Copilot")


def test_health_openapi_response_model(client):
    schema = client.get("/openapi.json").json()

    response_schema = schema["paths"]["/health"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]

    assert response_schema["$ref"] == ("#/components/schemas/HealthResponse")


def test_health_openapi_status_constraint(client):
    schema = client.get("/openapi.json").json()

    status_schema = schema["components"]["schemas"]["HealthResponse"]["properties"][
        "status"
    ]

    assert status_schema["type"] == "string"
    assert status_schema["const"] == "ok"
    assert status_schema["default"] == "ok"


def test_legacy_ask_endpoint_removed(client):
    response = client.post(
        "/ask",
        json={"question": "Apple revenue"},
    )

    assert response.status_code == 404


@pytest.fixture
def mock_rag_service(monkeypatch):
    response = RAGResponse(
        answer="Apple gross margin was 48.8%. [Source 1]",
        sources=[
            SourceResponse(
                source_number=1,
                chunk_id="chunk-001",
                text="Total gross margin was 48.8%.",
            )
        ],
        cited_sources=[1],
        citations_valid=True,
        insufficient_evidence=False,
    )

    service = Mock(return_value=response)

    monkeypatch.setattr(main, "run_rag_service", service)

    return service


def test_rag_endpoint_success(client, mock_rag_service):
    response = client.post(
        "/v1/rag",
        json={"question": "Apple gross margin", "k": 5},
    )

    assert response.status_code == 200
    assert response.json() == (mock_rag_service.return_value.model_dump(mode="json"))

    mock_rag_service.assert_called_once_with(
        question="Apple gross margin",
        k=5,
    )


def test_rag_endpoint_default_k(client, mock_rag_service):
    response = client.post(
        "/v1/rag",
        json={"question": "Apple gross margin"},
    )

    assert response.status_code == 200

    mock_rag_service.assert_called_once_with(
        question="Apple gross margin",
        k=3,
    )


def test_rag_endpoint_normalizes_question(client, mock_rag_service):
    response = client.post(
        "/v1/rag",
        json={"question": "  Apple gross margin  "},
    )

    assert response.status_code == 200

    mock_rag_service.assert_called_once_with(
        question="Apple gross margin",
        k=3,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": "a" * 2001},
        {"question": "Apple revenue", "k": 0},
        {"question": "Apple revenue", "k": 11},
        {"question": "Apple revenue", "k": 3.5},
        {"question": "Apple revenue", "unexpected": True},
    ],
)
def test_rag_endpoint_rejects_invalid_requests(
    client,
    mock_rag_service,
    payload,
):
    response = client.post("/v1/rag", json=payload)

    assert response.status_code == 422
    mock_rag_service.assert_not_called()


def test_rag_endpoint_validation_error_details(
    client,
    mock_rag_service,
):
    response = client.post(
        "/v1/rag",
        json={"question": "Apple revenue", "k": 11},
    )

    assert response.status_code == 422

    error = response.json()["detail"][0]

    assert error["loc"] == ["body", "k"]
    assert error["type"] == "less_than_equal"

    mock_rag_service.assert_not_called()


def test_rag_endpoint_openapi_contract(client):
    schema = client.get("/openapi.json").json()
    endpoint = schema["paths"]["/v1/rag"]["post"]

    request_schema = endpoint["requestBody"]["content"]["application/json"]["schema"]

    response_schema = endpoint["responses"]["200"]["content"]["application/json"][
        "schema"
    ]

    assert request_schema["$ref"] == ("#/components/schemas/RAGRequest")

    assert response_schema["$ref"] == ("#/components/schemas/RAGResponse")


@pytest.fixture
def mock_agent_service(monkeypatch):
    response = AgentResponse(
        answer="The percentage change is 20%.",
        iterations=1,
        tool_calls=1,
        tool_results=[
            ToolResultResponse(
                name="calculate_percentage_change",
                success=True,
                output=20.0,
            )
        ],
    )

    service = Mock(return_value=response)

    monkeypatch.setattr(main, "run_agent_service", service)

    return service


def test_agent_endpoint_success(client, mock_agent_service):
    response = client.post(
        "/v1/agent",
        json={
            "question": "Calculate growth",
            "max_iterations": 3,
            "max_tool_calls": 6,
        },
    )

    assert response.status_code == 200
    assert response.json() == (mock_agent_service.return_value.model_dump(mode="json"))

    mock_agent_service.assert_called_once_with(
        question="Calculate growth",
        max_iterations=3,
        max_tool_calls=6,
    )


def test_agent_endpoint_default_limits(client, mock_agent_service):
    response = client.post(
        "/v1/agent",
        json={"question": "Calculate growth"},
    )

    assert response.status_code == 200

    mock_agent_service.assert_called_once_with(
        question="Calculate growth",
        max_iterations=5,
        max_tool_calls=10,
    )


def test_agent_endpoint_normalizes_question(client, mock_agent_service):
    response = client.post(
        "/v1/agent",
        json={"question": "  Calculate growth  "},
    )

    assert response.status_code == 200

    mock_agent_service.assert_called_once_with(
        question="Calculate growth",
        max_iterations=5,
        max_tool_calls=10,
    )


def test_agent_endpoint_accepts_zero_limits(client, mock_agent_service):
    mock_agent_service.return_value = AgentResponse(
        answer="Gross margin measures gross profitability.",
        iterations=0,
        tool_calls=0,
        tool_results=[],
    )

    response = client.post(
        "/v1/agent",
        json={
            "question": "Explain gross margin",
            "max_iterations": 0,
            "max_tool_calls": 0,
        },
    )

    assert response.status_code == 200
    assert response.json()["iterations"] == 0
    assert response.json()["tool_calls"] == 0
    assert response.json()["tool_results"] == []

    mock_agent_service.assert_called_once_with(
        question="Explain gross margin",
        max_iterations=0,
        max_tool_calls=0,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": "a" * 2001},
        {"question": "Research Apple", "max_iterations": -1},
        {"question": "Research Apple", "max_iterations": 11},
        {"question": "Research Apple", "max_iterations": 2.5},
        {"question": "Research Apple", "max_tool_calls": -1},
        {"question": "Research Apple", "max_tool_calls": 21},
        {"question": "Research Apple", "max_tool_calls": 2.5},
        {"question": "Research Apple", "k": 3},
    ],
)
def test_agent_endpoint_rejects_invalid_requests(
    client,
    mock_agent_service,
    payload,
):
    response = client.post("/v1/agent", json=payload)

    assert response.status_code == 422
    mock_agent_service.assert_not_called()


def test_agent_endpoint_reports_multiple_validation_errors(
    client,
    mock_agent_service,
):
    response = client.post(
        "/v1/agent",
        json={
            "question": "",
            "max_iterations": -1,
            "max_tool_calls": 21,
        },
    )

    assert response.status_code == 422

    errors = {tuple(error["loc"]): error["type"] for error in response.json()["detail"]}

    assert errors == {
        ("body", "question"): "string_too_short",
        ("body", "max_iterations"): "greater_than_equal",
        ("body", "max_tool_calls"): "less_than_equal",
    }

    mock_agent_service.assert_not_called()


def test_agent_endpoint_openapi_contract(client):
    schema = client.get("/openapi.json").json()
    endpoint = schema["paths"]["/v1/agent"]["post"]

    request_schema = endpoint["requestBody"]["content"]["application/json"]["schema"]

    response_schema = endpoint["responses"]["200"]["content"]["application/json"][
        "schema"
    ]

    assert request_schema["$ref"] == ("#/components/schemas/AgentRequest")

    assert response_schema["$ref"] == ("#/components/schemas/AgentResponse")


@pytest.mark.parametrize(
    "endpoint,service_name",
    [
        ("/v1/rag", "run_rag_service"),
        ("/v1/agent", "run_agent_service"),
    ],
)
@pytest.mark.parametrize(
    "error_class,status_code,error_code,message",
    [
        (
            InvalidInputError,
            400,
            "invalid_input",
            "The request contains invalid input.",
        ),
        (
            RetrievalError,
            503,
            "retrieval_unavailable",
            "Document retrieval is unavailable.",
        ),
        (
            LLMRequestError,
            502,
            "llm_request_failed",
            "The language model request failed.",
        ),
        (
            ResponseValidationError,
            502,
            "invalid_llm_response",
            "The language model returned an invalid response.",
        ),
        (
            AgentExecutionLimitError,
            422,
            "agent_execution_limit",
            "The agent exceeded its execution limits.",
        ),
        (
            CopilotError,
            500,
            "internal_error",
            "An internal error occurred.",
        ),
    ],
)
def test_domain_exception_mapping(
    client,
    monkeypatch,
    endpoint,
    service_name,
    error_class,
    status_code,
    error_code,
    message,
):
    service = Mock(side_effect=error_class("Sensitive internal information"))

    monkeypatch.setattr(main, service_name, service)

    response = client.post(
        endpoint,
        json={"question": "Research Apple"},
    )

    assert response.status_code == status_code
    assert response.json() == {
        "error_code": error_code,
        "message": message,
    }

    assert "Sensitive internal information" not in response.text


def test_unknown_domain_exception(client, monkeypatch):
    class UnknownCopilotError(CopilotError):
        pass

    monkeypatch.setattr(
        main,
        "run_rag_service",
        Mock(side_effect=UnknownCopilotError("Internal detail")),
    )

    response = client.post(
        "/v1/rag",
        json={"question": "Research Apple"},
    )

    assert response.status_code == 500
    assert response.json() == {
        "error_code": "internal_error",
        "message": "An internal error occurred.",
    }


@pytest.mark.parametrize(
    "error_class,expected_level,expected_status",
    [
        (InvalidInputError, logging.WARNING, 400),
        (AgentExecutionLimitError, logging.WARNING, 422),
        (LLMRequestError, logging.ERROR, 502),
        (RetrievalError, logging.ERROR, 503),
        (CopilotError, logging.ERROR, 500),
    ],
)
def test_domain_exception_logging(
    client,
    monkeypatch,
    caplog,
    error_class,
    expected_level,
    expected_status,
):
    monkeypatch.setattr(
        main,
        "run_rag_service",
        Mock(side_effect=error_class("Sensitive internal detail")),
    )

    logger_name = "financial_research_copilot.api.error_handlers"

    with caplog.at_level(logging.WARNING, logger=logger_name):
        response = client.post(
            "/v1/rag",
            json={"question": "Research Apple"},
        )

    assert response.status_code == expected_status

    records = [record for record in caplog.records if record.name == logger_name]

    assert len(records) == 1

    record = records[0]

    assert record.levelno == expected_level
    assert "/v1/rag" in record.getMessage()
    assert error_class.__name__ in record.getMessage()
    assert str(expected_status) in record.getMessage()
    assert "Sensitive internal detail" not in record.getMessage()


def test_request_validation_remains_unchanged(
    client,
    mock_rag_service,
):
    response = client.post(
        "/v1/rag",
        json={"question": ""},
    )

    assert response.status_code == 422
    assert "detail" in response.json()
    assert "error_code" not in response.json()

    mock_rag_service.assert_not_called()


def test_unexpected_exception_is_not_swallowed(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        main,
        "run_rag_service",
        Mock(side_effect=RuntimeError("Unexpected bug")),
    )

    with pytest.raises(RuntimeError, match="Unexpected bug"):
        client.post(
            "/v1/rag",
            json={"question": "Research Apple"},
        )


def test_unexpected_exception_returns_http_500(monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", "test-key")

    monkeypatch.setattr(
        main,
        "run_rag_service",
        Mock(side_effect=RuntimeError("Unexpected bug")),
    )

    with TestClient(
        main.app,
        raise_server_exceptions=False,
        headers={"X-API-Key": "test-key"},
    ) as error_client:
        response = error_client.post(
            "/v1/rag",
            json={"question": "Research Apple"},
        )

    assert response.status_code == 500


def test_public_api_routes(client):
    schema = client.get("/openapi.json").json()

    assert set(schema["paths"]) == {
        "/health",
        "/ready",
        "/v1/rag",
        "/v1/agent",
    }
