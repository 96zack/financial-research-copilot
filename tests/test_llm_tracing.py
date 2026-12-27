from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError

from financial_research_copilot.exceptions import LLMRequestError
from financial_research_copilot.generation import llm_client
from financial_research_copilot.observability import tracing
from financial_research_copilot.observability.metrics import ModelPricing


@pytest.fixture
def llm_response():
    return SimpleNamespace(
        output_text="Test answer",
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            total_tokens=1200,
        ),
    )


@pytest.fixture
def pricing():
    return ModelPricing(
        input_cost_per_million=1.0,
        output_cost_per_million=5.0,
    )


@pytest.fixture
def mock_sleep(monkeypatch):
    sleep = Mock()

    monkeypatch.setattr(
        "financial_research_copilot.generation.retry.time.sleep",
        sleep,
    )

    return sleep


def make_connection_error():
    return APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/responses",
        )
    )


def test_llm_request_creates_span(llm_response):
    operation = Mock(return_value=llm_response)

    with tracing.start_trace() as trace:
        result = llm_client.execute_llm_request(
            operation=operation,
            model="test-model",
            operation_name="text_generation",
        )

    assert result is llm_response

    request_spans = [span for span in trace.spans if span.name == "llm_request"]

    assert len(request_spans) == 1

    span = request_spans[0]

    assert span.success is True
    assert span.error_type is None
    assert span.duration_ms >= 0

    operation.assert_called_once()


def test_llm_request_records_attributes(llm_response, pricing):
    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(
            operation=lambda: llm_response,
            model="test-model",
            operation_name="text_generation",
            max_attempts=3,
            pricing=pricing,
        )

    span = next(span for span in trace.spans if span.name == "llm_request")

    assert span.attributes["model"] == "test-model"
    assert span.attributes["operation"] == "text_generation"
    assert span.attributes["max_attempts"] == 3
    assert span.attributes["input_tokens"] == 1000
    assert span.attributes["output_tokens"] == 200
    assert span.attributes["total_tokens"] == 1200
    assert span.attributes["estimated_cost_usd"] == pytest.approx(0.002)


def test_llm_request_without_active_trace(llm_response):
    operation = Mock(return_value=llm_response)

    result = llm_client.execute_llm_request(
        operation=operation,
    )

    assert result is llm_response
    assert tracing.get_current_trace() is None
    assert tracing.get_current_span_id() is None

    operation.assert_called_once()


def test_llm_request_missing_usage():
    response = SimpleNamespace(output_text="Test answer")

    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(
            operation=lambda: response,
        )

    span = next(span for span in trace.spans if span.name == "llm_request")

    assert span.success is True
    assert span.attributes["input_tokens"] is None
    assert span.attributes["output_tokens"] is None
    assert span.attributes["total_tokens"] is None
    assert span.attributes["estimated_cost_usd"] is None


def test_llm_request_records_provider_failure():
    error = APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/responses",
        )
    )

    operation = Mock(side_effect=error)

    with tracing.start_trace() as trace:
        with pytest.raises(LLMRequestError) as exc_info:
            llm_client.execute_llm_request(
                operation=operation,
                max_attempts=1,
            )

    span = next(span for span in trace.spans if span.name == "llm_request")

    assert span.success is False
    assert span.error_type == "LLMRequestError"
    assert exc_info.value.__cause__ is error

    operation.assert_called_once()


def test_llm_request_preserves_unexpected_exception():
    error = ValueError("Invalid request")
    operation = Mock(side_effect=error)

    with tracing.start_trace() as trace:
        with pytest.raises(ValueError) as exc_info:
            llm_client.execute_llm_request(
                operation=operation,
            )

    span = next(span for span in trace.spans if span.name == "llm_request")

    assert exc_info.value is error
    assert span.success is False
    assert span.error_type == "ValueError"


def test_llm_request_telemetry_failure_preserves_response(
    monkeypatch,
    llm_response,
    caplog,
):
    monkeypatch.setattr(
        llm_client,
        "build_llm_request_metrics",
        Mock(side_effect=RuntimeError("Telemetry failed")),
    )

    with tracing.start_trace() as trace:
        result = llm_client.execute_llm_request(
            operation=lambda: llm_response,
            model="test-model",
        )

    span = next(span for span in trace.spans if span.name == "llm_request")

    assert result is llm_response
    assert span.success is True
    assert span.attributes["model"] == "test-model"
    assert "Failed to record LLM telemetry" in caplog.text


def test_llm_request_telemetry_failure_preserves_exception(
    monkeypatch,
):
    monkeypatch.setattr(
        llm_client,
        "build_llm_request_metrics",
        Mock(side_effect=RuntimeError("Telemetry failed")),
    )

    original_error = ValueError("Original failure")

    with tracing.start_trace() as trace:
        with pytest.raises(ValueError) as exc_info:
            llm_client.execute_llm_request(
                operation=Mock(side_effect=original_error),
            )

    assert exc_info.value is original_error

    span = next(span for span in trace.spans if span.name == "llm_request")

    assert span.success is False
    assert span.error_type == "ValueError"


def test_llm_request_nested_inside_agent(llm_response):
    with tracing.start_trace() as trace:
        with tracing.start_span("agent_execution"):
            llm_client.execute_llm_request(
                operation=lambda: llm_response,
            )

    agent_span = next(span for span in trace.spans if span.name == "agent_execution")

    request_span = next(span for span in trace.spans if span.name == "llm_request")

    assert request_span.parent_span_id == agent_span.span_id
    assert request_span.trace_id == agent_span.trace_id
    assert agent_span.success is True
    assert request_span.success is True


def test_llm_request_restores_parent_context(llm_response):
    with tracing.start_trace():
        with tracing.start_span("agent_execution"):
            parent_id = tracing.get_current_span_id()

            llm_client.execute_llm_request(
                operation=lambda: llm_response,
            )

            assert tracing.get_current_span_id() == parent_id


def test_successful_request_records_one_attempt(llm_response):
    operation = Mock(return_value=llm_response)

    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(operation=operation)

    assert len(trace.spans) == 2

    attempt, request = trace.spans

    assert attempt.name == "llm_attempt"
    assert request.name == "llm_request"

    assert attempt.success is True
    assert request.success is True

    assert attempt.attributes["attempt_number"] == 1
    assert request.attributes["attempt_count"] == 1


def test_attempt_records_attributes(llm_response):
    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(
            operation=lambda: llm_response,
            model="test-model",
            operation_name="source_grounding",
            max_attempts=5,
        )

    attempt = trace.spans[0]

    assert attempt.attributes == {
        "model": "test-model",
        "operation": "source_grounding",
        "attempt_number": 1,
        "max_attempts": 5,
    }


def test_attempt_has_correct_parent(llm_response):
    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(
            operation=lambda: llm_response,
        )

    attempt, request = trace.spans

    assert attempt.parent_span_id == request.span_id
    assert attempt.trace_id == request.trace_id
    assert attempt.span_id != request.span_id


def test_retry_records_all_attempts(llm_response, mock_sleep):
    operation = Mock(
        side_effect=[
            make_connection_error(),
            make_connection_error(),
            llm_response,
        ]
    )

    with tracing.start_trace() as trace:
        result = llm_client.execute_llm_request(
            operation=operation,
            max_attempts=3,
        )

    assert result is llm_response
    assert operation.call_count == 3
    assert mock_sleep.call_count == 2

    assert len(trace.spans) == 4

    attempts = trace.spans[:3]
    request = trace.spans[3]

    assert all(span.name == "llm_attempt" for span in attempts)

    assert request.name == "llm_request"
    assert request.success is True
    assert request.attributes["attempt_count"] == 3


def test_retry_attempt_numbering(llm_response, mock_sleep):
    operation = Mock(
        side_effect=[
            make_connection_error(),
            make_connection_error(),
            llm_response,
        ]
    )

    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(operation=operation)

    numbers = [
        span.attributes["attempt_number"]
        for span in trace.spans
        if span.name == "llm_attempt"
    ]

    assert numbers == [1, 2, 3]


def test_retry_attempt_success_sequence(llm_response, mock_sleep):
    operation = Mock(
        side_effect=[
            make_connection_error(),
            make_connection_error(),
            llm_response,
        ]
    )

    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(operation=operation)

    attempts = trace.spans[:3]

    assert [span.success for span in attempts] == [
        False,
        False,
        True,
    ]

    assert [span.error_type for span in attempts] == [
        "APIConnectionError",
        "APIConnectionError",
        None,
    ]


def test_retry_attempts_share_parent(llm_response, mock_sleep):
    operation = Mock(
        side_effect=[
            make_connection_error(),
            make_connection_error(),
            llm_response,
        ]
    )

    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(operation=operation)

    attempts = trace.spans[:3]
    request = trace.spans[-1]

    assert all(span.parent_span_id == request.span_id for span in attempts)

    assert len({span.span_id for span in attempts}) == 3


def test_retry_exhaustion_records_failure(mock_sleep):
    operation = Mock(side_effect=make_connection_error())

    with tracing.start_trace() as trace:
        with pytest.raises(LLMRequestError):
            llm_client.execute_llm_request(
                operation=operation,
                max_attempts=3,
            )

    assert operation.call_count == 3
    assert mock_sleep.call_count == 2
    assert len(trace.spans) == 4

    attempts = trace.spans[:3]
    request = trace.spans[-1]

    assert all(span.success is False for span in attempts)
    assert request.success is False
    assert request.attributes["attempt_count"] == 3


def test_retry_exhaustion_exception_translation(mock_sleep):
    operation = Mock(side_effect=make_connection_error())

    with tracing.start_trace() as trace:
        with pytest.raises(LLMRequestError):
            llm_client.execute_llm_request(
                operation=operation,
                max_attempts=3,
            )

    attempts = trace.spans[:3]
    request = trace.spans[-1]

    assert all(span.error_type == "APIConnectionError" for span in attempts)

    assert request.error_type == "LLMRequestError"


def test_non_retryable_error_records_one_attempt(mock_sleep):
    operation = Mock(side_effect=ValueError("Invalid input"))

    with tracing.start_trace() as trace:
        with pytest.raises(ValueError):
            llm_client.execute_llm_request(
                operation=operation,
                max_attempts=3,
            )

    operation.assert_called_once()
    mock_sleep.assert_not_called()

    assert len(trace.spans) == 2

    attempt, request = trace.spans

    assert attempt.error_type == "ValueError"
    assert request.error_type == "ValueError"
    assert request.attributes["attempt_count"] == 1


def test_attempt_count_resets_between_requests(
    llm_response,
    mock_sleep,
):
    first_operation = Mock(
        side_effect=[
            make_connection_error(),
            llm_response,
        ]
    )

    second_operation = Mock(return_value=llm_response)

    with tracing.start_trace() as trace:
        llm_client.execute_llm_request(
            operation=first_operation,
        )

        llm_client.execute_llm_request(
            operation=second_operation,
        )

    requests = [span for span in trace.spans if span.name == "llm_request"]

    attempts = [span for span in trace.spans if span.name == "llm_attempt"]

    assert len(requests) == 2

    assert requests[0].attributes["attempt_count"] == 2
    assert requests[1].attributes["attempt_count"] == 1

    assert [span.attributes["attempt_number"] for span in attempts] == [1, 2, 1]
