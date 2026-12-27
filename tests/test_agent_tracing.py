import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from financial_research_copilot.agents import financial_agent
from financial_research_copilot.exceptions import (
    AgentExecutionLimitError,
    LLMRequestError,
    ResponseValidationError,
)
from financial_research_copilot.observability import tracing


def make_response(
    response_id: str,
    text: str = "",
    calls: list | None = None,
):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=text,
        output=calls or [],
    )


def make_tool_call(
    call_id: str,
    old_value: float = 100,
    new_value: float = 120,
):
    return SimpleNamespace(
        type="function_call",
        call_id=call_id,
        name="calculate_percentage_change",
        arguments=json.dumps(
            {
                "old_value": old_value,
                "new_value": new_value,
            }
        ),
    )


@pytest.fixture
def mock_llm(monkeypatch):
    generate = Mock()
    continuation = Mock()

    monkeypatch.setattr(
        financial_agent,
        "generate_tool_response",
        generate,
    )

    monkeypatch.setattr(
        financial_agent,
        "continue_tool_response",
        continuation,
    )

    return generate, continuation


def get_agent_span(trace):
    return next(span for span in trace.spans if span.name == "agent_execution")


def test_direct_answer_records_agent_span(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        text="Direct answer",
    )

    with tracing.start_trace() as trace:
        result = financial_agent.run_agent("Test question")

    span = get_agent_span(trace)

    assert result.answer == "Direct answer"
    assert span.success is True
    assert span.error_type is None
    assert span.parent_span_id is None
    assert span.duration_ms >= 0

    assert span.attributes == {
        "max_iterations": 5,
        "max_tool_calls": 10,
        "iterations": 0,
        "tool_call_count": 0,
        "tool_failure_count": 0,
    }

    continuation.assert_not_called()


def test_agent_records_custom_limits(mock_llm):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        text="Direct answer",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent(
            "Test question",
            max_iterations=7,
            max_tool_calls=15,
        )

    span = get_agent_span(trace)

    assert span.attributes["max_iterations"] == 7
    assert span.attributes["max_tool_calls"] == 15


def test_agent_records_single_tool(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Revenue increased by 20%.",
    )

    with tracing.start_trace() as trace:
        result = financial_agent.run_agent("Calculate growth.")

    span = get_agent_span(trace)

    assert span.success is True
    assert span.attributes["iterations"] == 1
    assert span.attributes["tool_call_count"] == 1
    assert span.attributes["tool_failure_count"] == 0

    assert result.tool_results[0].output == pytest.approx(20.0)


def test_agent_records_multiple_tools_in_one_iteration(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1", 100, 120),
            make_tool_call("call_2", 80, 72),
        ],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Calculations completed.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate both changes.")

    span = get_agent_span(trace)

    assert span.attributes["iterations"] == 1
    assert span.attributes["tool_call_count"] == 2
    assert span.attributes["tool_failure_count"] == 0


def test_agent_records_multiple_iterations(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.side_effect = [
        make_response(
            "resp_2",
            calls=[make_tool_call("call_2")],
        ),
        make_response(
            "resp_3",
            text="Completed.",
        ),
    ]

    with tracing.start_trace() as trace:
        result = financial_agent.run_agent("Calculate twice.")

    span = get_agent_span(trace)

    assert result.iterations == 2
    assert span.attributes["iterations"] == 2
    assert span.attributes["tool_call_count"] == 2
    assert span.attributes["tool_failure_count"] == 0

    assert continuation.call_count == 2


def test_agent_records_recoverable_tool_failure(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 0, 120)],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Percentage change is undefined.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate growth.")

    agent_span = get_agent_span(trace)

    tool_span = next(span for span in trace.spans if span.name == "tool_execution")

    assert agent_span.success is True
    assert agent_span.attributes["tool_failure_count"] == 1
    assert agent_span.attributes["tool_call_count"] == 1

    assert tool_span.success is False
    assert tool_span.error_type == "InvalidInputError"


def test_agent_records_mixed_tool_results(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1", 100, 120),
            make_tool_call("call_2", 0, 120),
            make_tool_call("call_3", 80, 72),
        ],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Completed with one failed calculation.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate three changes.")

    span = get_agent_span(trace)

    assert span.success is True
    assert span.attributes["iterations"] == 1
    assert span.attributes["tool_call_count"] == 3
    assert span.attributes["tool_failure_count"] == 1


def test_agent_records_iteration_exhaustion(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.return_value = make_response(
        "resp_2",
        calls=[make_tool_call("call_2")],
    )

    with tracing.start_trace() as trace:
        with pytest.raises(AgentExecutionLimitError):
            financial_agent.run_agent(
                "Keep calculating.",
                max_iterations=1,
            )

    span = get_agent_span(trace)

    assert span.success is False
    assert span.error_type == "AgentExecutionLimitError"
    assert span.attributes["iterations"] == 1
    assert span.attributes["tool_call_count"] == 1


def test_agent_records_tool_budget_exhaustion(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1"),
            make_tool_call("call_2"),
        ],
    )

    with tracing.start_trace() as trace:
        with pytest.raises(AgentExecutionLimitError):
            financial_agent.run_agent(
                "Calculate twice.",
                max_tool_calls=1,
            )

    span = get_agent_span(trace)

    assert span.success is False
    assert span.error_type == "AgentExecutionLimitError"
    assert span.attributes["iterations"] == 0
    assert span.attributes["tool_call_count"] == 0

    continuation.assert_not_called()


def test_agent_records_initial_llm_failure(mock_llm):
    generate, _ = mock_llm

    generate.side_effect = LLMRequestError("Provider failed")

    with tracing.start_trace() as trace:
        with pytest.raises(LLMRequestError):
            financial_agent.run_agent("Test question")

    span = get_agent_span(trace)

    assert span.success is False
    assert span.error_type == "LLMRequestError"
    assert span.attributes["iterations"] == 0
    assert span.attributes["tool_call_count"] == 0


def test_agent_records_continuation_failure(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.side_effect = LLMRequestError("Provider failed")

    with tracing.start_trace() as trace:
        with pytest.raises(LLMRequestError):
            financial_agent.run_agent("Calculate growth.")

    span = get_agent_span(trace)

    assert span.success is False
    assert span.error_type == "LLMRequestError"
    assert span.attributes["iterations"] == 1
    assert span.attributes["tool_call_count"] == 1


def test_agent_records_empty_answer_failure(mock_llm):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        text="   ",
    )

    with tracing.start_trace() as trace:
        with pytest.raises(ResponseValidationError):
            financial_agent.run_agent("Test question")

    span = get_agent_span(trace)

    assert span.success is False
    assert span.error_type == "ResponseValidationError"


def test_agent_inherits_api_context(mock_llm):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        text="Direct answer",
    )

    with tracing.start_trace() as trace:
        with tracing.start_span("api_request"):
            financial_agent.run_agent("Test question")

    agent_span = get_agent_span(trace)

    api_span = next(span for span in trace.spans if span.name == "api_request")

    assert agent_span.parent_span_id == api_span.span_id
    assert agent_span.trace_id == api_span.trace_id


def test_agent_works_without_active_trace(mock_llm):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        text="Direct answer",
    )

    result = financial_agent.run_agent("Test question")

    assert result.answer == "Direct answer"
    assert tracing.get_current_trace() is None
    assert tracing.get_current_span_id() is None


def get_iteration_spans(trace):
    return [span for span in trace.spans if span.name == "agent_iteration"]


def test_direct_answer_has_no_iteration_spans(mock_llm):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        text="Direct answer",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Test question")

    assert get_iteration_spans(trace) == []


def test_single_iteration_records_attributes(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Completed.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate growth.")

    iterations = get_iteration_spans(trace)

    assert len(iterations) == 1

    span = iterations[0]

    assert span.success is True
    assert span.error_type is None
    assert span.duration_ms >= 0

    assert span.attributes == {
        "iteration_number": 1,
        "tool_call_count": 1,
        "tool_failure_count": 0,
    }


def test_multiple_tools_share_iteration(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1"),
            make_tool_call("call_2"),
        ],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Completed.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate twice.")

    iterations = get_iteration_spans(trace)

    assert len(iterations) == 1
    assert iterations[0].attributes["tool_call_count"] == 2


def test_iteration_is_child_of_agent(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Completed.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate growth.")

    agent = get_agent_span(trace)
    iteration = get_iteration_spans(trace)[0]

    assert iteration.parent_span_id == agent.span_id
    assert iteration.trace_id == agent.trace_id


def test_tools_are_children_of_iteration(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1"),
            make_tool_call("call_2"),
        ],
    )

    continuation.return_value = make_response(
        "resp_2",
        text="Completed.",
    )

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate twice.")

    iteration = get_iteration_spans(trace)[0]

    tools = [span for span in trace.spans if span.name == "tool_execution"]

    assert len(tools) == 2

    assert all(tool.parent_span_id == iteration.span_id for tool in tools)


def test_iteration_numbering(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    continuation.side_effect = [
        make_response(
            "resp_2",
            calls=[make_tool_call("call_2")],
        ),
        make_response(
            "resp_3",
            text="Completed.",
        ),
    ]

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate twice.")

    iterations = get_iteration_spans(trace)

    assert len(iterations) == 2

    assert [span.attributes["iteration_number"] for span in iterations] == [1, 2]

    assert iterations[0].span_id != iterations[1].span_id


def test_iteration_failure_counts_are_independent(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1", 0, 100),
            make_tool_call("call_2", 0, 200),
        ],
    )

    continuation.side_effect = [
        make_response(
            "resp_2",
            calls=[make_tool_call("call_3", 100, 120)],
        ),
        make_response(
            "resp_3",
            text="Recovered.",
        ),
    ]

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate changes.")

    first, second = get_iteration_spans(trace)
    agent = get_agent_span(trace)

    assert first.attributes["tool_failure_count"] == 2
    assert second.attributes["tool_failure_count"] == 0

    assert first.attributes["tool_call_count"] == 2
    assert second.attributes["tool_call_count"] == 1

    assert agent.attributes["tool_failure_count"] == 2
    assert agent.attributes["tool_call_count"] == 3

    assert first.success is True
    assert second.success is True
    assert agent.success is True


def test_continuation_failure_marks_iteration_failed(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1"),
            make_tool_call("call_2"),
        ],
    )

    continuation.side_effect = LLMRequestError("Provider failed")

    with tracing.start_trace() as trace:
        with pytest.raises(LLMRequestError):
            financial_agent.run_agent("Calculate growth.")

    iteration = get_iteration_spans(trace)[0]
    agent = get_agent_span(trace)

    assert iteration.success is False
    assert iteration.error_type == "LLMRequestError"
    assert iteration.attributes["tool_call_count"] == 2
    assert iteration.attributes["tool_failure_count"] == 0

    assert agent.success is False


def test_budget_exhaustion_creates_no_iteration(mock_llm):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    with tracing.start_trace() as trace:
        with pytest.raises(AgentExecutionLimitError):
            financial_agent.run_agent(
                "Calculate growth.",
                max_iterations=0,
            )

    assert get_iteration_spans(trace) == []


def test_unexpected_tool_error_preserves_unknown_failure_count(
    mock_llm,
    monkeypatch,
):
    generate, _ = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    monkeypatch.setattr(
        financial_agent,
        "execute_tool_calls",
        Mock(side_effect=RuntimeError("Unexpected failure")),
    )

    with tracing.start_trace() as trace:
        with pytest.raises(RuntimeError):
            financial_agent.run_agent("Calculate growth.")

    iteration = get_iteration_spans(trace)[0]

    assert iteration.success is False
    assert iteration.error_type == "RuntimeError"
    assert iteration.attributes["tool_failure_count"] is None


def test_continuation_runs_inside_iteration(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1")],
    )

    def simulated_continuation(*args, **kwargs):
        with tracing.start_span("llm_request"):
            return make_response(
                "resp_2",
                text="Completed.",
            )

    continuation.side_effect = simulated_continuation

    with tracing.start_trace() as trace:
        financial_agent.run_agent("Calculate growth.")

    iteration = get_iteration_spans(trace)[0]

    llm_span = next(span for span in trace.spans if span.name == "llm_request")

    assert llm_span.parent_span_id == iteration.span_id
