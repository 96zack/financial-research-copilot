import json
from unittest.mock import Mock

import pytest

from financial_research_copilot.exceptions import RetrievalError
from financial_research_copilot.observability import tracing
from financial_research_copilot.tools import executor
from financial_research_copilot.tools.registry import ToolSpec


def make_tool_call(
    name: str = "calculate_percentage_change",
    arguments: str | None = None,
    call_id: str = "call_001",
):
    if arguments is None:
        arguments = json.dumps(
            {
                "old_value": 100,
                "new_value": 120,
            }
        )

    return executor.ToolCall(
        call_id=call_id,
        name=name,
        arguments=arguments,
    )


def test_successful_tool_creates_span():
    call = make_tool_call()

    with tracing.start_trace() as trace:
        result = executor.execute_tool_call(call)

    assert result.success is True
    assert result.output == pytest.approx(20.0)

    assert len(trace.spans) == 1

    span = trace.spans[0]

    assert span.name == "tool_execution"
    assert span.success is True
    assert span.error_type is None
    assert span.duration_ms >= 0


def test_tool_span_records_attributes():
    call = make_tool_call()

    with tracing.start_trace() as trace:
        executor.execute_tool_call(call)

    span = trace.spans[0]

    assert span.attributes == {
        "tool_name": "calculate_percentage_change",
        "call_id": "call_001",
    }


def test_tool_execution_without_trace():
    call = make_tool_call()

    result = executor.execute_tool_call(call)

    assert result.success is True
    assert result.output == pytest.approx(20.0)
    assert tracing.get_current_trace() is None


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("unknown_tool", "{}"),
        ("calculate_percentage_change", "invalid-json"),
        ("calculate_percentage_change", "[]"),
        ("calculate_percentage_change", "{}"),
        (
            "calculate_percentage_change",
            '{"old_value": 0, "new_value": 120}',
        ),
        (
            "calculate_percentage_change",
            '{"old_value": "invalid", "new_value": 120}',
        ),
    ],
)
def test_invalid_tool_call_records_failed_span(name, arguments):
    call = make_tool_call(
        name=name,
        arguments=arguments,
    )

    with tracing.start_trace() as trace:
        result = executor.execute_tool_call(call)

    assert result.success is False
    assert result.error_type == "InvalidInputError"

    assert len(trace.spans) == 1

    span = trace.spans[0]

    assert span.success is False
    assert span.error_type == "InvalidInputError"
    assert span.attributes["tool_name"] == name


def test_retrieval_failure_records_failed_span(monkeypatch):
    original_tool = executor.get_tool("search_filings")

    failing_tool = ToolSpec(
        name=original_tool.name,
        schema=original_tool.schema,
        handler=Mock(side_effect=RetrievalError("Vector store unavailable")),
    )

    monkeypatch.setattr(
        executor,
        "get_tool",
        Mock(return_value=failing_tool),
    )

    call = make_tool_call(
        name="search_filings",
        arguments='{"query": "Apple revenue", "k": 3}',
    )

    with tracing.start_trace() as trace:
        result = executor.execute_tool_call(call)

    assert result.success is False
    assert result.error_type == "RetrievalError"

    span = trace.spans[0]

    assert span.success is False
    assert span.error_type == "RetrievalError"

    failing_tool.handler.assert_called_once()


def test_unexpected_tool_error_propagates(monkeypatch):
    original_tool = executor.get_tool("calculate_percentage_change")

    error = RuntimeError("Unexpected failure")

    failing_tool = ToolSpec(
        name=original_tool.name,
        schema=original_tool.schema,
        handler=Mock(side_effect=error),
    )

    monkeypatch.setattr(
        executor,
        "get_tool",
        Mock(return_value=failing_tool),
    )

    with tracing.start_trace() as trace:
        with pytest.raises(RuntimeError) as exc_info:
            executor.execute_tool_call(make_tool_call())

    assert exc_info.value is error

    span = trace.spans[0]

    assert span.success is False
    assert span.error_type == "RuntimeError"


def test_tool_span_has_correct_parent():
    with tracing.start_trace() as trace:
        with tracing.start_span("agent_execution"):
            executor.execute_tool_call(make_tool_call())

    tool_span, agent_span = trace.spans

    assert tool_span.parent_span_id == agent_span.span_id
    assert tool_span.trace_id == agent_span.trace_id
    assert agent_span.success is True


def test_tool_failure_allows_agent_recovery():
    call = make_tool_call(
        arguments='{"old_value": 0, "new_value": 120}',
    )

    with tracing.start_trace() as trace:
        with tracing.start_span("agent_execution"):
            result = executor.execute_tool_call(call)

    tool_span, agent_span = trace.spans

    assert result.success is False
    assert tool_span.success is False
    assert agent_span.success is True


def test_multiple_tools_preserve_execution_order():
    calls = [
        make_tool_call(call_id="call_1"),
        make_tool_call(
            call_id="call_2",
            arguments='{"old_value": 0, "new_value": 120}',
        ),
        make_tool_call(call_id="call_3"),
    ]

    with tracing.start_trace() as trace:
        results = executor.execute_tool_calls(calls)

    assert len(results) == 3
    assert len(trace.spans) == 3

    assert [span.attributes["call_id"] for span in trace.spans] == [
        "call_1",
        "call_2",
        "call_3",
    ]

    assert [span.success for span in trace.spans] == [True, False, True]
