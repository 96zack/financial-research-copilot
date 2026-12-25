import asyncio
import threading
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from financial_research_copilot.api import main
from financial_research_copilot.api.schemas import (
    AgentResponse,
    RAGResponse,
)
from financial_research_copilot.observability.trace_store import (
    iter_traces,
)
from financial_research_copilot.observability.tracing import (
    get_current_span_id,
    get_current_trace,
    get_current_trace_id,
    start_span,
)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", "test-api-key")

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers():
    return {"X-API-Key": "test-api-key"}


@pytest.fixture
def trace_path(tmp_path):
    return tmp_path / "traces.jsonl"


# ============================================================
# Public endpoints
# ============================================================


@pytest.mark.parametrize(
    "endpoint",
    ["/health", "/ready"],
)
def test_public_endpoint_has_trace_header(client, endpoint):
    response = client.get(endpoint)

    assert "X-Trace-ID" in response.headers
    assert len(response.headers["X-Trace-ID"]) == 32


def test_health_trace_persisted(client, trace_path):
    response = client.get("/health")

    assert response.status_code == 200

    records = list(iter_traces(trace_path))

    assert len(records) == 1

    trace = records[0]

    assert trace["trace_id"] == response.headers["X-Trace-ID"]
    assert len(trace["spans"]) == 1

    span = trace["spans"][0]

    assert span["name"] == "http_request"
    assert span["parent_span_id"] is None
    assert span["success"] is True
    assert span["attributes"] == {
        "http_method": "GET",
        "http_route": "/health",
        "http_status_code": 200,
        "http_success": True,
    }


def test_readiness_trace_persisted(client, trace_path):
    response = client.get("/ready")

    records = list(iter_traces(trace_path))

    assert len(records) == 1

    span = records[0]["spans"][-1]

    assert span["attributes"]["http_route"] == "/ready"
    assert span["attributes"]["http_status_code"] == response.status_code


# ============================================================
# Authentication and validation failures
# ============================================================


@pytest.mark.parametrize(
    "endpoint",
    ["/v1/rag", "/v1/agent"],
)
def test_unauthorized_request_is_traced(
    client,
    trace_path,
    endpoint,
):
    response = client.post(
        endpoint,
        json={"question": "Test question"},
    )

    assert response.status_code == 401
    assert "X-Trace-ID" in response.headers

    records = list(iter_traces(trace_path))

    assert len(records) == 1

    trace = records[0]
    span = trace["spans"][-1]

    assert trace["trace_id"] == response.headers["X-Trace-ID"]
    assert span["attributes"]["http_status_code"] == 401
    assert span["attributes"]["http_success"] is False
    assert span["attributes"]["http_route"] == endpoint


@pytest.mark.parametrize(
    "endpoint",
    ["/v1/rag", "/v1/agent"],
)
def test_validation_failure_is_traced(
    client,
    auth_headers,
    trace_path,
    endpoint,
):
    response = client.post(
        endpoint,
        headers=auth_headers,
        json={"question": ""},
    )

    assert response.status_code == 422

    records = list(iter_traces(trace_path))

    assert len(records) == 1

    span = records[0]["spans"][-1]

    assert span["attributes"]["http_status_code"] == 422
    assert span["attributes"]["http_success"] is False


def test_unknown_route_is_traced(client, trace_path):
    response = client.get("/nonexistent/12345")

    assert response.status_code == 404

    records = list(iter_traces(trace_path))

    span = records[0]["spans"][-1]

    assert span["attributes"]["http_route"] == "unknown"
    assert span["attributes"]["http_status_code"] == 404
    assert span["attributes"]["http_success"] is False

    assert "12345" not in str(records)


# ============================================================
# Successful research endpoints
# ============================================================


def test_rag_endpoint_trace(
    client,
    auth_headers,
    trace_path,
    monkeypatch,
):
    mock_service = Mock(
        return_value=RAGResponse(
            answer="Test answer",
            sources=[],
            cited_sources=[],
            citations_valid=True,
            insufficient_evidence=False,
        )
    )

    monkeypatch.setattr(main, "run_rag_service", mock_service)

    response = client.post(
        "/v1/rag",
        headers=auth_headers,
        json={"question": "Test question"},
    )

    assert response.status_code == 200

    records = list(iter_traces(trace_path))

    assert len(records) == 1

    trace = records[0]
    span = trace["spans"][-1]

    assert trace["trace_id"] == response.headers["X-Trace-ID"]
    assert span["attributes"]["http_route"] == "/v1/rag"
    assert span["attributes"]["http_method"] == "POST"
    assert span["attributes"]["http_success"] is True

    mock_service.assert_called_once()


def test_agent_endpoint_trace(
    client,
    auth_headers,
    trace_path,
    monkeypatch,
):
    mock_service = Mock(
        return_value=AgentResponse(
            answer="Test answer",
            iterations=0,
            tool_calls=0,
            tool_results=[],
        )
    )

    monkeypatch.setattr(main, "run_agent_service", mock_service)

    response = client.post(
        "/v1/agent",
        headers=auth_headers,
        json={"question": "Test question"},
    )

    assert response.status_code == 200

    records = list(iter_traces(trace_path))

    trace = records[0]

    assert trace["trace_id"] == response.headers["X-Trace-ID"]

    span = trace["spans"][-1]

    assert span["attributes"]["http_route"] == "/v1/agent"
    assert span["attributes"]["http_status_code"] == 200
    assert span["attributes"]["http_success"] is True


# ============================================================
# Context propagation
# ============================================================


def test_sync_endpoint_receives_active_trace(
    client,
    auth_headers,
    trace_path,
    monkeypatch,
):
    captured = {}

    def fake_service(**kwargs):
        captured["trace"] = get_current_trace()
        captured["trace_id"] = get_current_trace_id()
        captured["span_id"] = get_current_span_id()
        captured["thread_id"] = threading.get_ident()

        return AgentResponse(
            answer="Test answer",
            iterations=0,
            tool_calls=0,
            tool_results=[],
        )

    monkeypatch.setattr(main, "run_agent_service", fake_service)

    response = client.post(
        "/v1/agent",
        headers=auth_headers,
        json={"question": "Test question"},
    )

    assert response.status_code == 200
    assert captured["trace"] is not None
    assert captured["trace_id"] == response.headers["X-Trace-ID"]
    assert captured["span_id"] is not None

    records = list(iter_traces(trace_path))
    root_span = records[0]["spans"][-1]

    assert captured["span_id"] == root_span["span_id"]


def test_sync_endpoint_records_nested_spans(
    client,
    auth_headers,
    trace_path,
    monkeypatch,
):
    def fake_service(**kwargs):
        with start_span("agent_execution"):
            with start_span("llm_request"):
                pass

        return AgentResponse(
            answer="Test answer",
            iterations=0,
            tool_calls=0,
            tool_results=[],
        )

    monkeypatch.setattr(main, "run_agent_service", fake_service)

    response = client.post(
        "/v1/agent",
        headers=auth_headers,
        json={"question": "Test question"},
    )

    assert response.status_code == 200

    records = list(iter_traces(trace_path))

    assert len(records) == 1

    spans = records[0]["spans"]

    assert len(spans) == 3

    llm, agent, http = spans

    assert llm["name"] == "llm_request"
    assert agent["name"] == "agent_execution"
    assert http["name"] == "http_request"

    assert llm["parent_span_id"] == agent["span_id"]
    assert agent["parent_span_id"] == http["span_id"]
    assert http["parent_span_id"] is None

    assert all(span["trace_id"] == response.headers["X-Trace-ID"] for span in spans)


# ============================================================
# Sensitive information protection
# ============================================================


def test_api_trace_excludes_sensitive_information(
    client,
    trace_path,
):
    response = client.post(
        "/v1/agent?token=private-query-token",
        headers={"X-API-Key": "private-api-key"},
        json={"question": "Confidential portfolio information"},
    )

    assert response.status_code == 401

    content = trace_path.read_text(encoding="utf-8")

    assert "private-api-key" not in content
    assert "private-query-token" not in content
    assert "Confidential portfolio information" not in content


# ============================================================
# Multiple requests
# ============================================================


def test_multiple_requests_generate_independent_traces(
    client,
    trace_path,
):
    responses = [client.get("/health") for _ in range(5)]

    trace_ids = [response.headers["X-Trace-ID"] for response in responses]

    assert len(set(trace_ids)) == 5

    records = list(iter_traces(trace_path))

    assert len(records) == 5

    assert {record["trace_id"] for record in records} == set(trace_ids)


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ============================================================
# Concurrent HTTP requests
# ============================================================


@pytest.mark.anyio
async def test_concurrent_requests_have_unique_trace_ids(
    trace_path,
):
    transport = ASGITransport(app=main.app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        responses = await asyncio.gather(*(client.get("/health") for _ in range(20)))

    assert all(response.status_code == 200 for response in responses)

    trace_ids = [response.headers["X-Trace-ID"] for response in responses]

    assert len(trace_ids) == 20
    assert len(set(trace_ids)) == 20

    records = list(iter_traces(trace_path, strict=True))

    assert len(records) == 20
    assert {record["trace_id"] for record in records} == set(trace_ids)


@pytest.mark.anyio
async def test_concurrent_requests_have_independent_root_spans(
    trace_path,
):
    transport = ASGITransport(app=main.app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        await asyncio.gather(*(client.get("/health") for _ in range(20)))

    records = list(iter_traces(trace_path, strict=True))

    assert len(records) == 20

    span_ids = set()

    for record in records:
        assert len(record["spans"]) == 1

        span = record["spans"][0]

        assert span["trace_id"] == record["trace_id"]
        assert span["parent_span_id"] is None
        assert span["name"] == "http_request"
        assert span["success"] is True

        span_ids.add(span["span_id"])

    assert len(span_ids) == 20


@pytest.mark.anyio
async def test_concurrent_mixed_http_outcomes(
    trace_path,
    monkeypatch,
):
    monkeypatch.setenv("COPILOT_API_KEY", "test-api-key")

    transport = ASGITransport(app=main.app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        responses = await asyncio.gather(
            client.get("/health"),
            client.get("/nonexistent"),
            client.post(
                "/v1/agent",
                json={"question": "Test question"},
            ),
            client.post(
                "/v1/rag",
                headers={"X-API-Key": "test-api-key"},
                json={"question": ""},
            ),
        )

    expected_statuses = [200, 404, 401, 422]

    assert [response.status_code for response in responses] == expected_statuses

    records = list(iter_traces(trace_path, strict=True))

    assert len(records) == 4

    records_by_id = {record["trace_id"]: record for record in records}

    for response in responses:
        trace_id = response.headers["X-Trace-ID"]
        record = records_by_id[trace_id]
        span = record["spans"][-1]

        assert span["attributes"]["http_status_code"] == response.status_code
        assert span["attributes"]["http_success"] is (response.status_code < 400)


# ============================================================
# Concurrent nested span isolation
# ============================================================


@pytest.mark.anyio
async def test_concurrent_nested_spans_are_isolated(
    trace_path,
    monkeypatch,
):
    monkeypatch.setenv("COPILOT_API_KEY", "test-api-key")

    barrier = threading.Barrier(2, timeout=10)

    def fake_service(question, **kwargs):
        with start_span(
            "agent_execution",
            {"request_marker": question},
        ):
            barrier.wait()

            with start_span(
                "tool_execution",
                {"request_marker": question},
            ):
                pass

        return AgentResponse(
            answer=question,
            iterations=0,
            tool_calls=0,
            tool_results=[],
        )

    monkeypatch.setattr(main, "run_agent_service", fake_service)

    transport = ASGITransport(app=main.app)

    questions = ["request-A", "request-B"]

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"X-API-Key": "test-api-key"},
    ) as client:
        responses = await asyncio.gather(
            *(
                client.post(
                    "/v1/agent",
                    json={"question": question},
                )
                for question in questions
            )
        )

    assert all(response.status_code == 200 for response in responses)

    records = list(iter_traces(trace_path, strict=True))

    assert len(records) == 2

    records_by_id = {record["trace_id"]: record for record in records}

    assert len(records_by_id) == 2

    for question, response in zip(questions, responses, strict=True):
        trace_id = response.headers["X-Trace-ID"]

        record = records_by_id[trace_id]
        spans = record["spans"]

        assert len(spans) == 3

        tool, agent, http = spans

        assert tool["name"] == "tool_execution"
        assert agent["name"] == "agent_execution"
        assert http["name"] == "http_request"

        assert tool["attributes"]["request_marker"] == question
        assert agent["attributes"]["request_marker"] == question

        assert tool["parent_span_id"] == agent["span_id"]
        assert agent["parent_span_id"] == http["span_id"]
        assert http["parent_span_id"] is None

        assert all(span["trace_id"] == trace_id for span in spans)


# ============================================================
# Concurrent filesystem integrity
# ============================================================


@pytest.mark.anyio
async def test_concurrent_trace_file_integrity(trace_path):
    transport = ASGITransport(app=main.app)

    request_count = 50

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        responses = await asyncio.gather(
            *(client.get("/health") for _ in range(request_count))
        )

    assert all(response.status_code == 200 for response in responses)

    lines = trace_path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == request_count

    records = list(iter_traces(trace_path, strict=True))

    assert len(records) == request_count

    assert len({record["trace_id"] for record in records}) == request_count


@pytest.mark.anyio
async def test_concurrent_requests_leave_no_active_context(
    trace_path,
):
    assert get_current_trace() is None
    assert get_current_span_id() is None

    transport = ASGITransport(app=main.app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        await asyncio.gather(*(client.get("/health") for _ in range(10)))

    assert get_current_trace() is None
    assert get_current_trace_id() is None
    assert get_current_span_id() is None
