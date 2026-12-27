from contextvars import Context
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from financial_research_copilot.observability import tracing
from financial_research_copilot.observability.tracing import (
    Span,
    Trace,
)


def make_span(
    span_id: str = "S1",
    parent_span_id: str | None = None,
) -> Span:
    """Create a sample span for testing."""
    return Span(
        trace_id="T1",
        span_id=span_id,
        parent_span_id=parent_span_id,
        name="llm_generation",
        started_at=datetime.now(timezone.utc),
        duration_ms=250.0,
        success=True,
    )


def test_span_creation():
    span = make_span()

    assert span.trace_id == "T1"
    assert span.span_id == "S1"
    assert span.name == "llm_generation"
    assert span.duration_ms == 250.0
    assert span.success is True


def test_root_span_has_no_parent():
    span = make_span()

    assert span.parent_span_id is None


def test_child_span_has_parent():
    span = make_span(
        span_id="S2",
        parent_span_id="S1",
    )

    assert span.parent_span_id == "S1"


def test_span_default_values():
    span = make_span()

    assert span.error_type is None
    assert span.attributes == {}


def test_failed_span():
    span = Span(
        trace_id="T1",
        span_id="S1",
        parent_span_id=None,
        name="llm_generation",
        started_at=datetime.now(timezone.utc),
        duration_ms=500.0,
        success=False,
        error_type="LLMRequestError",
        attributes={"max_attempts": 3},
    )

    assert span.success is False
    assert span.error_type == "LLMRequestError"
    assert span.attributes["max_attempts"] == 3


def test_span_is_frozen():
    span = make_span()

    with pytest.raises(FrozenInstanceError):
        span.duration_ms = 999.0


def test_span_attributes_are_independent():
    span_1 = make_span("S1")
    span_2 = make_span("S2")

    span_1.attributes["model"] = "test-model"

    assert span_2.attributes == {}
    assert span_1.attributes is not span_2.attributes


def test_trace_creation():
    trace = Trace(trace_id="T1")

    assert trace.trace_id == "T1"
    assert trace.spans == []


def test_trace_can_accumulate_spans():
    trace = Trace(trace_id="T1")

    span_1 = make_span("S1")
    span_2 = make_span("S2", parent_span_id="S1")

    trace.spans.append(span_1)
    trace.spans.append(span_2)

    assert len(trace.spans) == 2
    assert trace.spans == [span_1, span_2]


def test_trace_spans_are_independent():
    trace_1 = Trace(trace_id="T1")
    trace_2 = Trace(trace_id="T2")

    trace_1.spans.append(make_span())

    assert len(trace_1.spans) == 1
    assert trace_2.spans == []
    assert trace_1.spans is not trace_2.spans


@pytest.fixture
def active_trace():
    """Activate a trace and restore the previous context afterward."""

    trace = Trace(trace_id="T1")

    trace_token = tracing._current_trace.set(trace)
    span_token = tracing._current_span_id.set("S1")

    try:
        yield trace
    finally:
        tracing._current_span_id.reset(span_token)
        tracing._current_trace.reset(trace_token)


def test_current_trace_defaults_to_none():
    assert tracing.get_current_trace() is None


def test_current_span_id_defaults_to_none():
    assert tracing.get_current_span_id() is None


def test_current_trace_id_defaults_to_none():
    assert tracing.get_current_trace_id() is None


def test_get_current_trace(active_trace):
    assert tracing.get_current_trace() is active_trace


def test_get_current_trace_id(active_trace):
    assert tracing.get_current_trace_id() == "T1"


def test_get_current_span_id(active_trace):
    assert tracing.get_current_span_id() == "S1"


def test_trace_id_derived_from_active_trace(active_trace):
    new_trace = Trace(trace_id="T2")

    token = tracing._current_trace.set(new_trace)

    try:
        assert tracing.get_current_trace_id() == "T2"
    finally:
        tracing._current_trace.reset(token)

    assert tracing.get_current_trace_id() == "T1"


def test_nested_span_restores_parent(active_trace):
    token = tracing._current_span_id.set("S2")

    try:
        assert tracing.get_current_span_id() == "S2"
    finally:
        tracing._current_span_id.reset(token)

    assert tracing.get_current_span_id() == "S1"


def test_context_isolation(active_trace):
    independent_context = Context()

    assert independent_context.run(tracing.get_current_trace) is None

    assert independent_context.run(tracing.get_current_span_id) is None

    assert tracing.get_current_trace_id() == "T1"
    assert tracing.get_current_span_id() == "S1"


def test_independent_context_does_not_modify_parent(active_trace):
    independent_context = Context()

    def activate_other_trace():
        tracing._current_trace.set(Trace(trace_id="T2"))
        tracing._current_span_id.set("S2")

        assert tracing.get_current_trace_id() == "T2"
        assert tracing.get_current_span_id() == "S2"

    independent_context.run(activate_other_trace)

    assert tracing.get_current_trace_id() == "T1"
    assert tracing.get_current_span_id() == "S1"


def test_start_trace_creates_trace():
    with tracing.start_trace() as trace:
        assert isinstance(trace, Trace)
        assert trace.spans == []
        assert tracing.get_current_trace() is trace


def test_start_trace_activates_trace_id():
    with tracing.start_trace() as trace:
        assert tracing.get_current_trace_id() == trace.trace_id
        assert tracing.get_current_span_id() is None


def test_start_trace_generates_unique_ids():
    with tracing.start_trace() as first:
        first_id = first.trace_id

    with tracing.start_trace() as second:
        second_id = second.trace_id

    assert first_id != second_id


def test_start_trace_restores_context():
    with tracing.start_trace():
        assert tracing.get_current_trace() is not None

    assert tracing.get_current_trace() is None
    assert tracing.get_current_trace_id() is None
    assert tracing.get_current_span_id() is None


def test_nested_trace_restores_outer_trace():
    with tracing.start_trace() as outer:
        with tracing.start_trace() as inner:
            assert inner.trace_id != outer.trace_id
            assert tracing.get_current_trace() is inner

        assert tracing.get_current_trace() is outer


def test_new_trace_clears_previous_span(active_trace):
    assert tracing.get_current_span_id() == "S1"

    with tracing.start_trace():
        assert tracing.get_current_span_id() is None

    assert tracing.get_current_span_id() == "S1"


def test_start_trace_preserves_exception():
    with pytest.raises(ValueError, match="Something failed"):
        with tracing.start_trace():
            raise ValueError("Something failed")


def test_start_trace_restores_context_after_exception(active_trace):
    with pytest.raises(RuntimeError):
        with tracing.start_trace():
            raise RuntimeError("Unexpected failure")

    assert tracing.get_current_trace() is active_trace
    assert tracing.get_current_trace_id() == "T1"
    assert tracing.get_current_span_id() == "S1"


def test_nested_traces_have_independent_spans():
    with tracing.start_trace() as outer:
        with tracing.start_trace() as inner:
            assert inner.spans is not outer.spans


def test_start_span_records_completed_span():
    with tracing.start_trace() as trace:
        with tracing.start_span("calculator"):
            pass

    assert len(trace.spans) == 1

    span = trace.spans[0]

    assert span.name == "calculator"
    assert span.trace_id == trace.trace_id
    assert span.parent_span_id is None
    assert span.success is True
    assert span.error_type is None
    assert span.duration_ms >= 0


def test_start_span_activates_span_id():
    with tracing.start_trace() as trace:
        with tracing.start_span("calculator"):
            active_id = tracing.get_current_span_id()

            assert active_id is not None

    assert trace.spans[0].span_id == active_id


def test_start_span_restores_context():
    with tracing.start_trace():
        with tracing.start_span("calculator"):
            assert tracing.get_current_span_id() is not None

        assert tracing.get_current_span_id() is None


def test_start_span_without_trace():
    operation = Mock()

    with tracing.start_span("calculator"):
        assert tracing.get_current_span_id() is None
        operation()

    operation.assert_called_once()


def test_start_span_without_trace_preserves_exception():
    with pytest.raises(ValueError, match="Invalid input"):
        with tracing.start_span("calculator"):
            raise ValueError("Invalid input")


def test_start_span_records_utc_timestamp():
    with tracing.start_trace() as trace:
        with tracing.start_span("calculator"):
            pass

    assert trace.spans[0].started_at.tzinfo == timezone.utc


def test_nested_span_parent_relationship():
    with tracing.start_trace() as trace:
        with tracing.start_span("agent"):
            with tracing.start_span("calculator"):
                pass

    child, parent = trace.spans

    assert child.parent_span_id == parent.span_id
    assert parent.parent_span_id is None
    assert child.trace_id == parent.trace_id


def test_nested_span_completion_order():
    with tracing.start_trace() as trace:
        with tracing.start_span("agent"):
            with tracing.start_span("search"):
                pass

            with tracing.start_span("calculator"):
                pass

    names = [span.name for span in trace.spans]

    assert names == ["search", "calculator", "agent"]


def test_nested_span_restores_active_parent():
    with tracing.start_trace():
        with tracing.start_span("agent"):
            parent_id = tracing.get_current_span_id()

            with tracing.start_span("calculator"):
                assert tracing.get_current_span_id() != parent_id

            assert tracing.get_current_span_id() == parent_id


def test_sibling_spans_share_parent():
    with tracing.start_trace() as trace:
        with tracing.start_span("agent"):
            with tracing.start_span("search"):
                pass

            with tracing.start_span("calculator"):
                pass

    search, calculator, agent = trace.spans

    assert search.parent_span_id == agent.span_id
    assert calculator.parent_span_id == agent.span_id
    assert search.span_id != calculator.span_id


def test_failed_span_records_error():
    with tracing.start_trace() as trace:
        with pytest.raises(ValueError):
            with tracing.start_span("calculator"):
                raise ValueError("Invalid calculation")

    span = trace.spans[0]

    assert span.success is False
    assert span.error_type == "ValueError"


def test_span_preserves_original_exception():
    original_error = ValueError("Invalid calculation")

    with tracing.start_trace():
        with pytest.raises(ValueError) as exc_info:
            with tracing.start_span("calculator"):
                raise original_error

    assert exc_info.value is original_error


def test_unhandled_error_marks_parent_and_child_failed():
    with tracing.start_trace() as trace:
        with pytest.raises(ValueError):
            with tracing.start_span("agent"):
                with tracing.start_span("calculator"):
                    raise ValueError("Invalid calculation")

    child, parent = trace.spans

    assert child.success is False
    assert parent.success is False
    assert child.error_type == "ValueError"
    assert parent.error_type == "ValueError"


def test_handled_error_keeps_parent_successful():
    with tracing.start_trace() as trace:
        with tracing.start_span("agent"):
            with pytest.raises(ValueError):
                with tracing.start_span("calculator"):
                    raise ValueError("Invalid calculation")

    child, parent = trace.spans

    assert child.success is False
    assert child.error_type == "ValueError"
    assert parent.success is True
    assert parent.error_type is None


def test_failed_span_restores_parent_context():
    with tracing.start_trace():
        with tracing.start_span("agent"):
            parent_id = tracing.get_current_span_id()

            with pytest.raises(RuntimeError):
                with tracing.start_span("search"):
                    raise RuntimeError("Search failed")

            assert tracing.get_current_span_id() == parent_id


def test_span_records_attributes():
    attributes = {
        "model": "test-model",
        "input_tokens": 100,
    }

    with tracing.start_trace() as trace:
        with tracing.start_span("llm", attributes):
            pass

    assert trace.spans[0].attributes == attributes


def test_span_copies_attributes():
    attributes = {"model": "original"}

    with tracing.start_trace() as trace:
        with tracing.start_span("llm", attributes):
            pass

    attributes["model"] = "modified"

    assert trace.spans[0].attributes["model"] == "original"
    assert trace.spans[0].attributes is not attributes


def test_span_default_attributes():
    with tracing.start_trace() as trace:
        with tracing.start_span("calculator"):
            pass

    assert trace.spans[0].attributes == {}


def test_span_duration_ms(monkeypatch):
    timer = Mock(side_effect=[100.0, 100.25])

    monkeypatch.setattr(
        tracing.time,
        "perf_counter",
        timer,
    )

    with tracing.start_trace() as trace:
        with tracing.start_span("calculator"):
            pass

    assert trace.spans[0].duration_ms == pytest.approx(250.0)
