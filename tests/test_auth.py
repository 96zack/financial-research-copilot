from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from financial_research_copilot.api import main
from financial_research_copilot.api.auth import (
    get_expected_api_key,
    require_api_key,
)

TEST_API_KEY = "test-copilot-secret"


@pytest.fixture
def configured_key(monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", TEST_API_KEY)
    return TEST_API_KEY


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


# 1. Configuration tests


def test_missing_server_key(monkeypatch):
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)

    assert get_expected_api_key() == ""


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_blank_server_key(monkeypatch, value):
    monkeypatch.setenv("COPILOT_API_KEY", value)

    assert get_expected_api_key() == ""


def test_configured_server_key(configured_key):
    assert get_expected_api_key() == configured_key


def test_server_key_whitespace(monkeypatch):
    monkeypatch.setenv(
        "COPILOT_API_KEY",
        f"  {TEST_API_KEY}  ",
    )

    assert get_expected_api_key() == TEST_API_KEY


# 2. Authentication dependency tests


def test_correct_api_key(configured_key):
    assert require_api_key(configured_key) is None


@pytest.mark.parametrize(
    "provided_key",
    [
        None,
        "",
        "incorrect-key",
        "test-copilot-secre",
        "test-copilot-secret ",
        "TEST-COPILOT-SECRET",
        "错误密钥",
    ],
)
def test_invalid_api_key(configured_key, provided_key):
    with pytest.raises(HTTPException) as exc_info:
        require_api_key(provided_key)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid or missing API key."
    assert exc_info.value.headers == {
        "WWW-Authenticate": "APIKey",
    }


@pytest.mark.parametrize(
    "provided_key",
    [None, "", TEST_API_KEY],
)
def test_unconfigured_authentication(monkeypatch, provided_key):
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        require_api_key(provided_key)

    assert exc_info.value.status_code == 503


# 3. HTTP endpoint protection tests


@pytest.fixture
def mock_services(monkeypatch):
    rag_service = Mock()
    agent_service = Mock()

    monkeypatch.setattr(main, "run_rag_service", rag_service)
    monkeypatch.setattr(main, "run_agent_service", agent_service)

    return rag_service, agent_service


@pytest.mark.parametrize("endpoint", ["/v1/rag", "/v1/agent"])
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": ""},
        {"X-API-Key": "incorrect-key"},
    ],
)
def test_unauthorized_request_blocks_service(
    client,
    configured_key,
    mock_services,
    endpoint,
    headers,
):
    response = client.post(
        endpoint,
        json={"question": "What was Apple's revenue?"},
        headers=headers,
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "APIKey"

    for service in mock_services:
        service.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/v1/rag", "/v1/agent"])
def test_missing_server_key_blocks_service(
    client,
    monkeypatch,
    mock_services,
    endpoint,
):
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)

    response = client.post(
        endpoint,
        json={"question": "What was Apple's revenue?"},
        headers={"X-API-Key": TEST_API_KEY},
    )

    assert response.status_code == 503

    for service in mock_services:
        service.assert_not_called()


def test_authenticated_rag_request(
    client,
    configured_key,
    mock_services,
):
    rag_service, agent_service = mock_services

    rag_service.return_value = {
        "answer": "Test answer",
        "sources": [],
        "cited_sources": [],
        "citations_valid": True,
        "insufficient_evidence": False,
    }

    response = client.post(
        "/v1/rag",
        json={"question": "Test question", "k": 3},
        headers={"X-API-Key": configured_key},
    )

    assert response.status_code == 200

    rag_service.assert_called_once_with(
        question="Test question",
        k=3,
    )
    agent_service.assert_not_called()


def test_authenticated_agent_request(
    client,
    configured_key,
    mock_services,
):
    rag_service, agent_service = mock_services

    agent_service.return_value = {
        "answer": "Test answer",
        "iterations": 0,
        "tool_calls": 0,
        "tool_results": [],
    }

    response = client.post(
        "/v1/agent",
        json={"question": "Test question"},
        headers={"X-API-Key": configured_key},
    )

    assert response.status_code == 200

    agent_service.assert_called_once_with(
        question="Test question",
        max_iterations=5,
        max_tool_calls=10,
    )
    rag_service.assert_not_called()


# 4. Public endpoint tests


@pytest.mark.parametrize(
    "endpoint",
    ["/health", "/docs", "/openapi.json"],
)
def test_public_endpoints(client, monkeypatch, endpoint):
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)

    response = client.get(endpoint)

    assert response.status_code == 200


def test_readiness_does_not_require_authentication(
    client,
    monkeypatch,
):
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)

    response = client.get("/ready")

    assert response.status_code in (200, 503)


# 5. OpenAPI security contract


@pytest.mark.parametrize("endpoint", ["/v1/rag", "/v1/agent"])
def test_openapi_security_scheme(client, endpoint):
    schema = client.get("/openapi.json").json()

    security_scheme = schema["components"]["securitySchemes"]["APIKeyHeader"]

    assert security_scheme["type"] == "apiKey"
    assert security_scheme["in"] == "header"
    assert security_scheme["name"] == "X-API-Key"

    assert {"APIKeyHeader": []} in (schema["paths"][endpoint]["post"]["security"])
