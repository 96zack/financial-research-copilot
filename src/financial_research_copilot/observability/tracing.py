import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class Span:
    """A completed operation within an execution trace."""

    trace_id: str
    span_id: str
    parent_span_id: str | None

    name: str
    started_at: datetime
    duration_ms: float

    success: bool

    error_type: str | None = None

    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    """A collection of completed spans for one request."""

    trace_id: str
    spans: list[Span] = field(default_factory=list)


_current_trace: ContextVar[Trace | None] = ContextVar(
    "current_trace",
    default=None,
)

_current_span_id: ContextVar[str | None] = ContextVar(
    "current_span_id",
    default=None,
)


def get_current_trace() -> Trace | None:
    """Return the active trace, if one exists."""

    return _current_trace.get()


def get_current_span_id() -> str | None:
    """Return the currently active span ID."""

    return _current_span_id.get()


def get_current_trace_id() -> str | None:
    """Return the active trace ID, if available."""

    current_trace = get_current_trace()

    if current_trace is None:
        return None

    return current_trace.trace_id


@contextmanager
def start_trace() -> Iterator[Trace]:
    """Create and activate a new execution trace."""

    trace = Trace(trace_id=uuid4().hex)

    trace_token = _current_trace.set(trace)

    span_token = _current_span_id.set(None)

    try:
        yield trace

    finally:
        _current_span_id.reset(span_token)

        _current_trace.reset(trace_token)


@contextmanager
def start_span(
    name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Measure and record an operation within the active trace."""

    current_trace = get_current_trace()
    if current_trace is None:
        yield
        return

    parent_span_id = get_current_span_id()
    new_span_id = uuid4().hex

    span_token = _current_span_id.set(new_span_id)

    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()

    success = False
    error_type = None

    try:
        yield
        success = True

    except Exception as error:
        error_type = type(error).__name__
        raise

    finally:
        end = time.perf_counter()
        duration_ms = (end - start) * 1000

        _current_span_id.reset(span_token)

        attributes = dict(attributes or {})
        completed_span = Span(
            trace_id=current_trace.trace_id,
            span_id=new_span_id,
            parent_span_id=parent_span_id,
            name=name,
            started_at=started_at,
            duration_ms=duration_ms,
            success=success,
            error_type=error_type,
            attributes=attributes,
        )

        current_trace.spans.append(completed_span)
