import pytest
from fastapi.testclient import TestClient

from financial_research_copilot.api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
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


def test_existing_ask_endpoint_preserved(client):
    response = client.post(
        "/ask",
        json={"question": "Apple revenue"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Mock answer for: Apple revenue",
        "sources": [],
    }
