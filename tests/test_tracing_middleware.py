import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Request, Response

from financial_research_copilot.api import tracing_middleware as middleware
from financial_research_copilot.api.tracing_middleware import (
    build_http_span_attributes,
    persist_trace,
    tracing_middleware,
)
from financial_research_copilot.observability.trace_store import iter_traces
from financial_research_copilot.observability.tracing import (
    Trace,
    get_current_span_id,
    get_current_trace,
    get_current_trace_id,
    start_span,
    start_trace,
)


def make_request(
    method: str = "POST",
    path: str = "/v1/agent",
    route_path: str | None = "/v1/agent",
) -> Request:
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [],
        "query_string": b"",
    }

    if route_path is not None:
        scope["route"] = SimpleNamespace(path=route_path)

    return Request(scope)


@pytest.mark.parametrize(
    "method",
    ["GET", "POST", "PUT", "DELETE", "PATCH"],
)
def test_http_method_preserved(method):
    request = make_request(method=method)

    attributes = build_http_span_attributes(request)

    assert attributes["http_method"] == method


@pytest.mark.parametrize(
    "status_code",
    [200, 201, 400, 401, 404, 422, 500, 502, 503, None],
)
def test_http_status_code_preserved(status_code):
    request = make_request()

    attributes = build_http_span_attributes(
        request,
        status_code,
    )

    assert attributes["http_status_code"] == status_code


def test_missing_route_uses_unknown():
    request = make_request(
        path="/unregistered/123",
        route_path=None,
    )

    attributes = build_http_span_attributes(request, 404)

    assert attributes["http_route"] == "unknown"


def test_uses_route_template():
    request = make_request(
        method="GET",
        path="/users/123",
        route_path="/users/{user_id}",
    )

    attributes = build_http_span_attributes(request, 200)

    assert attributes["http_route"] == "/users/{user_id}"
    assert "123" not in str(attributes)


def test_default_status_code_is_none():
    request = make_request()

    attributes = build_http_span_attributes(request)

    assert attributes["http_status_code"] is None


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_middleware_returns_original_response():
    request = make_request()
    response = Response(status_code=200)

    call_next = AsyncMock(return_value=response)

    result = await tracing_middleware(request, call_next)

    assert result is response


@pytest.mark.anyio
async def test_middleware_awaits_call_next_once():
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    await tracing_middleware(request, call_next)

    call_next.assert_awaited_once_with(request)


@pytest.mark.anyio
async def test_middleware_creates_active_trace():
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()
        captured["trace_id"] = get_current_trace_id()
        return Response(status_code=200)

    await tracing_middleware(request, call_next)

    assert captured["trace"] is not None
    assert captured["trace_id"] is not None
    assert captured["trace"].trace_id == captured["trace_id"]


@pytest.mark.anyio
async def test_middleware_creates_http_span():
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()
        captured["span_id"] = get_current_span_id()
        return Response(status_code=200)

    await tracing_middleware(request, call_next)

    trace = captured["trace"]

    assert len(trace.spans) == 1

    span = trace.spans[0]

    assert span.name == "http_request"
    assert span.span_id == captured["span_id"]
    assert span.parent_span_id is None
    assert span.success is True
    assert span.error_type is None
    assert span.duration_ms >= 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status_code",
    [200, 201, 400, 401, 422, 500, 503],
)
async def test_middleware_records_http_status(status_code):
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()
        return Response(status_code=status_code)

    await tracing_middleware(request, call_next)

    span = captured["trace"].spans[0]

    assert span.attributes["http_status_code"] == status_code
    assert span.attributes["http_method"] == "POST"
    assert span.attributes["http_route"] == "/v1/agent"


@pytest.mark.anyio
async def test_middleware_updates_route_after_execution():
    request = make_request(
        method="GET",
        path="/users/123",
        route_path=None,
    )

    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()
        request.scope["route"] = SimpleNamespace(
            path="/users/{user_id}",
        )
        return Response(status_code=200)

    await tracing_middleware(request, call_next)

    span = captured["trace"].spans[0]

    assert span.attributes["http_route"] == "/users/{user_id}"
    assert span.attributes["http_status_code"] == 200


@pytest.mark.anyio
async def test_middleware_records_nested_spans():
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()

        with start_span("agent_execution"):
            pass

        return Response(status_code=200)

    await tracing_middleware(request, call_next)

    trace = captured["trace"]

    assert len(trace.spans) == 2

    child, parent = trace.spans

    assert child.name == "agent_execution"
    assert parent.name == "http_request"
    assert child.parent_span_id == parent.span_id
    assert child.trace_id == parent.trace_id


@pytest.mark.anyio
async def test_middleware_cleans_up_context():
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    await tracing_middleware(request, call_next)

    assert get_current_trace() is None
    assert get_current_trace_id() is None
    assert get_current_span_id() is None


@pytest.mark.anyio
async def test_middleware_restores_outer_trace():
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    with start_trace() as outer_trace:
        with start_span("outer_span"):
            outer_span_id = get_current_span_id()

            await tracing_middleware(request, call_next)

            assert get_current_trace() is outer_trace
            assert get_current_span_id() == outer_span_id


@pytest.mark.anyio
async def test_middleware_propagates_unexpected_exception():
    request = make_request()

    error = RuntimeError("Unexpected failure")
    call_next = AsyncMock(side_effect=error)

    with pytest.raises(RuntimeError) as exc_info:
        await tracing_middleware(request, call_next)

    assert exc_info.value is error


@pytest.mark.anyio
async def test_middleware_records_exception():
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()
        raise RuntimeError("Unexpected failure")

    with pytest.raises(RuntimeError):
        await tracing_middleware(request, call_next)

    trace = captured["trace"]
    span = trace.spans[0]

    assert span.success is False
    assert span.error_type == "RuntimeError"


@pytest.mark.anyio
async def test_middleware_cleans_up_after_exception():
    request = make_request()
    call_next = AsyncMock(side_effect=RuntimeError("Failure"))

    with pytest.raises(RuntimeError):
        await tracing_middleware(request, call_next)

    assert get_current_trace() is None
    assert get_current_span_id() is None


# ============================================================
# Updated existing tests
# ============================================================


def test_build_http_span_attributes():
    request = make_request()

    attributes = build_http_span_attributes(request, 200)

    assert attributes == {
        "http_method": "POST",
        "http_route": "/v1/agent",
        "http_status_code": 200,
        "http_success": True,
    }


def test_sensitive_information_excluded():
    request = make_request()

    request.scope["headers"] = [
        (b"x-api-key", b"secret-api-key"),
        (b"authorization", b"Bearer secret-token"),
    ]

    request.scope["query_string"] = b"password=secret-password"

    attributes = build_http_span_attributes(request, 200)

    serialized = str(attributes)

    assert "secret-api-key" not in serialized
    assert "secret-token" not in serialized
    assert "secret-password" not in serialized

    assert set(attributes) == {
        "http_method",
        "http_route",
        "http_status_code",
        "http_success",
    }


# ============================================================
# HTTP success classification
# ============================================================


@pytest.mark.parametrize(
    "status_code, expected",
    [
        (None, None),
        (200, True),
        (201, True),
        (204, True),
        (301, True),
        (399, True),
        (400, False),
        (401, False),
        (403, False),
        (422, False),
        (500, False),
        (502, False),
        (503, False),
    ],
)
def test_http_success_classification(status_code, expected):
    request = make_request()

    attributes = build_http_span_attributes(
        request,
        status_code,
    )

    assert attributes["http_success"] is expected


# ============================================================
# Trace ID response headers
# ============================================================


@pytest.mark.anyio
async def test_middleware_adds_trace_id_header():
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    response = await tracing_middleware(request, call_next)

    assert "X-Trace-ID" in response.headers

    trace_id = response.headers["X-Trace-ID"]

    assert len(trace_id) == 32
    assert all(char in "0123456789abcdef" for char in trace_id)


@pytest.mark.anyio
async def test_trace_header_matches_active_trace():
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace_id"] = get_current_trace_id()
        return Response(status_code=200)

    response = await tracing_middleware(request, call_next)

    assert response.headers["X-Trace-ID"] == captured["trace_id"]


@pytest.mark.anyio
async def test_different_requests_have_unique_trace_ids():
    request_one = make_request()
    request_two = make_request()

    response_one = await tracing_middleware(
        request_one,
        AsyncMock(return_value=Response(status_code=200)),
    )

    response_two = await tracing_middleware(
        request_two,
        AsyncMock(return_value=Response(status_code=200)),
    )

    assert response_one.headers["X-Trace-ID"] != response_two.headers["X-Trace-ID"]


@pytest.mark.anyio
async def test_middleware_preserves_existing_headers():
    request = make_request()

    original_response = Response(
        status_code=200,
        headers={
            "X-Custom-Header": "original-value",
            "Cache-Control": "no-cache",
        },
    )

    call_next = AsyncMock(return_value=original_response)

    response = await tracing_middleware(request, call_next)

    assert response.headers["X-Custom-Header"] == "original-value"
    assert response.headers["Cache-Control"] == "no-cache"
    assert "X-Trace-ID" in response.headers


@pytest.mark.anyio
async def test_middleware_preserves_response_body():
    request = make_request()

    original_response = Response(
        content="Original response body",
        status_code=200,
    )

    response = await tracing_middleware(
        request,
        AsyncMock(return_value=original_response),
    )

    assert response.body == b"Original response body"
    assert response.status_code == 200


# ============================================================
# Handled HTTP failures
# ============================================================


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422, 500, 502, 503],
)
async def test_handled_http_failure(status_code):
    request = make_request()
    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()
        return Response(status_code=status_code)

    response = await tracing_middleware(request, call_next)

    trace = captured["trace"]
    span = trace.spans[0]

    assert response.status_code == status_code
    assert response.headers["X-Trace-ID"] == trace.trace_id

    assert span.success is True
    assert span.error_type is None

    assert span.attributes["http_status_code"] == status_code
    assert span.attributes["http_success"] is False


# ============================================================
# Unexpected exceptions
# ============================================================


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exception_type",
    [RuntimeError, ValueError, TypeError],
)
async def test_unhandled_exception_records_http_failure(
    exception_type,
):
    request = make_request()
    captured = {}

    error = exception_type("Unexpected application failure")

    async def call_next(request):
        captured["trace"] = get_current_trace()
        raise error

    with pytest.raises(exception_type) as exc_info:
        await tracing_middleware(request, call_next)

    span = captured["trace"].spans[0]

    assert exc_info.value is error

    assert span.success is False
    assert span.error_type == exception_type.__name__

    assert span.attributes["http_status_code"] == 500
    assert span.attributes["http_success"] is False


@pytest.mark.anyio
async def test_exception_preserves_matched_route():
    request = make_request(
        method="GET",
        path="/users/123",
        route_path=None,
    )

    captured = {}

    async def call_next(request):
        captured["trace"] = get_current_trace()

        request.scope["route"] = SimpleNamespace(
            path="/users/{user_id}",
        )

        raise RuntimeError("Unexpected failure")

    with pytest.raises(RuntimeError):
        await tracing_middleware(request, call_next)

    span = captured["trace"].spans[0]

    assert span.attributes["http_route"] == "/users/{user_id}"
    assert span.attributes["http_status_code"] == 500
    assert span.attributes["http_success"] is False


@pytest.mark.anyio
async def test_persist_trace_delegates_to_worker(monkeypatch):
    trace = Trace(trace_id="T1")
    mock_run_sync = AsyncMock(return_value=True)

    monkeypatch.setattr(
        middleware.to_thread,
        "run_sync",
        mock_run_sync,
    )

    result = await persist_trace(trace)

    assert result is True

    mock_run_sync.assert_awaited_once_with(
        middleware.try_save_trace,
        trace,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("expected", [True, False])
async def test_persist_trace_preserves_return_value(
    monkeypatch,
    expected,
):
    trace = Trace(trace_id="T1")

    mock_save = Mock(return_value=expected)

    monkeypatch.setattr(
        middleware,
        "try_save_trace",
        mock_save,
    )

    result = await persist_trace(trace)

    assert result is expected
    mock_save.assert_called_once_with(trace)


@pytest.mark.anyio
async def test_persist_trace_runs_in_worker_thread(monkeypatch):
    trace = Trace(trace_id="T1")

    event_loop_thread = threading.get_ident()
    captured = {}

    def fake_save(trace):
        captured["thread_id"] = threading.get_ident()
        return True

    monkeypatch.setattr(
        middleware,
        "try_save_trace",
        fake_save,
    )

    result = await persist_trace(trace)

    assert result is True
    assert captured["thread_id"] != event_loop_thread


@pytest.mark.anyio
async def test_persist_trace_writes_real_file(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "traces.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(path))

    trace = Trace(trace_id="T1")

    result = await persist_trace(trace)

    assert result is True
    assert path.is_file()

    records = list(iter_traces(path))

    assert len(records) == 1
    assert records[0]["trace_id"] == "T1"
    assert records[0]["spans"] == []


@pytest.mark.anyio
async def test_persist_trace_appends_multiple_traces(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "traces.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(path))

    for i in range(3):
        trace = Trace(trace_id=f"T{i}")
        assert await persist_trace(trace) is True

    records = list(iter_traces(path))

    assert len(records) == 3
    assert [record["trace_id"] for record in records] == [
        "T0",
        "T1",
        "T2",
    ]


@pytest.mark.anyio
async def test_persist_trace_handles_storage_failure(
    monkeypatch,
    tmp_path,
):
    directory = tmp_path / "directory"
    directory.mkdir()

    monkeypatch.setenv(
        "TRACE_STORE_PATH",
        str(directory),
    )

    trace = Trace(trace_id="T1")

    result = await persist_trace(trace)

    assert result is False


@pytest.mark.anyio
async def test_persist_trace_preserves_completed_spans(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "traces.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(path))

    with start_trace() as trace:
        with start_span("http_request"):
            with start_span("agent_execution"):
                pass

    assert await persist_trace(trace) is True

    records = list(iter_traces(path))
    spans = records[0]["spans"]

    assert len(spans) == 2
    assert spans[0]["name"] == "agent_execution"
    assert spans[1]["name"] == "http_request"
    assert spans[0]["parent_span_id"] == spans[1]["span_id"]


# ============================================================
# Test storage isolation
# ============================================================


@pytest.fixture
def mock_persist(monkeypatch):
    mock = AsyncMock(return_value=True)

    monkeypatch.setattr(
        middleware,
        "persist_trace",
        mock,
    )

    return mock


# ============================================================
# Successful persistence
# ============================================================


@pytest.mark.anyio
async def test_middleware_persists_trace_once(mock_persist):
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    await tracing_middleware(request, call_next)

    mock_persist.assert_awaited_once()


@pytest.mark.anyio
async def test_middleware_persists_matching_trace(mock_persist):
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    response = await tracing_middleware(request, call_next)

    trace = mock_persist.await_args.args[0]

    assert trace.trace_id == response.headers["X-Trace-ID"]


@pytest.mark.anyio
async def test_middleware_persists_completed_http_span(monkeypatch):
    request = make_request()
    captured = {}

    async def fake_persist(trace):
        captured["spans"] = list(trace.spans)
        captured["active_span"] = get_current_span_id()
        captured["active_trace"] = get_current_trace()
        return True

    monkeypatch.setattr(
        middleware,
        "persist_trace",
        fake_persist,
    )

    call_next = AsyncMock(return_value=Response(status_code=200))

    await tracing_middleware(request, call_next)

    assert len(captured["spans"]) == 1

    span = captured["spans"][0]

    assert span.name == "http_request"
    assert span.success is True
    assert span.attributes["http_status_code"] == 200
    assert captured["active_span"] is None
    assert captured["active_trace"].trace_id == span.trace_id


@pytest.mark.anyio
async def test_middleware_persists_nested_spans(mock_persist):
    request = make_request()

    async def call_next(request):
        with start_span("agent_execution"):
            with start_span("llm_request"):
                pass

        return Response(status_code=200)

    await tracing_middleware(request, call_next)

    trace = mock_persist.await_args.args[0]

    assert [span.name for span in trace.spans] == [
        "llm_request",
        "agent_execution",
        "http_request",
    ]

    llm, agent, http = trace.spans

    assert llm.parent_span_id == agent.span_id
    assert agent.parent_span_id == http.span_id
    assert http.parent_span_id is None


# ============================================================
# Persistence of application failures
# ============================================================


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 422, 500, 502, 503],
)
async def test_middleware_persists_handled_failure(
    mock_persist,
    status_code,
):
    request = make_request()

    call_next = AsyncMock(
        return_value=Response(status_code=status_code),
    )

    response = await tracing_middleware(request, call_next)

    mock_persist.assert_awaited_once()

    trace = mock_persist.await_args.args[0]
    span = trace.spans[0]

    assert response.status_code == status_code
    assert span.attributes["http_status_code"] == status_code
    assert span.attributes["http_success"] is False
    assert span.success is True


@pytest.mark.anyio
async def test_middleware_persists_unhandled_exception(mock_persist):
    request = make_request()
    error = RuntimeError("Application failure")

    call_next = AsyncMock(side_effect=error)

    with pytest.raises(RuntimeError) as exc_info:
        await tracing_middleware(request, call_next)

    assert exc_info.value is error

    mock_persist.assert_awaited_once()

    trace = mock_persist.await_args.args[0]
    span = trace.spans[0]

    assert span.success is False
    assert span.error_type == "RuntimeError"
    assert span.attributes["http_status_code"] == 500
    assert span.attributes["http_success"] is False


# ============================================================
# Persistence failure isolation
# ============================================================


@pytest.mark.anyio
async def test_persistence_false_preserves_response(mock_persist):
    mock_persist.return_value = False

    request = make_request()
    original_response = Response(status_code=200)

    call_next = AsyncMock(return_value=original_response)

    response = await tracing_middleware(request, call_next)

    assert response is original_response
    assert response.status_code == 200
    assert "X-Trace-ID" in response.headers


@pytest.mark.anyio
async def test_persistence_exception_preserves_response(
    mock_persist,
):
    mock_persist.side_effect = OSError("Disk failure")

    request = make_request()
    original_response = Response(status_code=200)

    call_next = AsyncMock(return_value=original_response)

    response = await tracing_middleware(request, call_next)

    assert response is original_response
    assert response.status_code == 200


@pytest.mark.anyio
async def test_persistence_failure_preserves_original_exception(
    mock_persist,
):
    mock_persist.side_effect = OSError("Disk failure")

    request = make_request()

    original_error = RuntimeError("Application failure")
    call_next = AsyncMock(side_effect=original_error)

    with pytest.raises(RuntimeError) as exc_info:
        await tracing_middleware(request, call_next)

    assert exc_info.value is original_error

    mock_persist.assert_awaited_once()


@pytest.mark.anyio
async def test_persistence_failure_logs_warning(
    mock_persist,
    caplog,
):
    mock_persist.side_effect = OSError("Disk failure")

    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    with caplog.at_level(logging.WARNING):
        response = await tracing_middleware(request, call_next)

    trace_id = response.headers["X-Trace-ID"]

    assert "Unexpected trace persistence failure" in caplog.text
    assert trace_id in caplog.text
    assert "OSError" in caplog.text


@pytest.mark.anyio
async def test_persistence_failure_excludes_sensitive_message(
    mock_persist,
    caplog,
):
    sensitive_message = "secret-api-key-12345"

    mock_persist.side_effect = RuntimeError(sensitive_message)

    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    with caplog.at_level(logging.WARNING):
        await tracing_middleware(request, call_next)

    assert "RuntimeError" in caplog.text
    assert sensitive_message not in caplog.text


@pytest.mark.anyio
async def test_persistence_failure_restores_context(mock_persist):
    mock_persist.side_effect = OSError("Disk failure")

    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    await tracing_middleware(request, call_next)

    assert get_current_trace() is None
    assert get_current_trace_id() is None
    assert get_current_span_id() is None


# ============================================================
# Real filesystem integration
# ============================================================


@pytest.mark.anyio
async def test_middleware_writes_real_trace(tmp_path):
    request = make_request()
    call_next = AsyncMock(return_value=Response(status_code=200))

    response = await tracing_middleware(request, call_next)

    path = tmp_path / "traces.jsonl"

    assert path.is_file()

    records = list(iter_traces(path))

    assert len(records) == 1

    record = records[0]

    assert record["trace_id"] == response.headers["X-Trace-ID"]
    assert len(record["spans"]) == 1

    span = record["spans"][0]

    assert span["name"] == "http_request"
    assert span["success"] is True
    assert span["attributes"]["http_status_code"] == 200


@pytest.mark.anyio
async def test_middleware_writes_real_failed_trace(tmp_path):
    request = make_request()

    call_next = AsyncMock(
        side_effect=RuntimeError("Application failure"),
    )

    with pytest.raises(RuntimeError):
        await tracing_middleware(request, call_next)

    records = list(iter_traces(tmp_path / "traces.jsonl"))

    assert len(records) == 1

    span = records[0]["spans"][0]

    assert span["success"] is False
    assert span["error_type"] == "RuntimeError"
    assert span["attributes"]["http_status_code"] == 500
    assert span["attributes"]["http_success"] is False
