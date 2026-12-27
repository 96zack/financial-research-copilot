import logging
from collections.abc import Awaitable, Callable
from typing import Any

from anyio import to_thread
from fastapi import Request, Response

from financial_research_copilot.observability.trace_store import (
    try_save_trace,
)
from financial_research_copilot.observability.tracing import (
    Trace,
    start_span,
    start_trace,
)

logger = logging.getLogger(__name__)


def build_http_span_attributes(
    request: Request,
    status_code: int | None = None,
) -> dict[str, Any]:
    """Build safe HTTP request tracing attributes."""

    route = request.scope.get("route")
    route_path = getattr(route, "path", "unknown")
    success = None if status_code is None else status_code < 400

    return {
        "http_method": request.method,
        "http_route": route_path,
        "http_status_code": status_code,
        "http_success": success,
    }


async def tracing_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Trace the execution of an incoming HTTP request."""

    with start_trace() as trace:
        attributes = build_http_span_attributes(request)
        try:
            with start_span("http_request", attributes):
                try:
                    response = await call_next(request)
                    attributes.update(
                        build_http_span_attributes(request, response.status_code)
                    )
                    response.headers["X-Trace-ID"] = trace.trace_id

                except Exception:
                    attributes.update(build_http_span_attributes(request, 500))
                    raise
        finally:
            try:
                await persist_trace(trace)
            except Exception as error:
                logger.warning(
                    "Unexpected trace persistence failure | trace_id=%s error_type=%s",
                    trace.trace_id,
                    type(error).__name__,
                )

    return response


async def persist_trace(trace: Trace) -> bool:
    """Persist a completed trace without blocking the event loop."""

    return await to_thread.run_sync(try_save_trace, trace)
