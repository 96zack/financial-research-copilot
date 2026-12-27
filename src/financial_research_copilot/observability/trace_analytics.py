import math

from dataclasses import dataclass
from typing import Any
from collections.abc import Iterable
from statistics import mean


@dataclass(frozen=True)
class HTTPMetrics:
    """Aggregated HTTP request metrics."""

    total_requests: int
    successful_requests: int
    failed_requests: int

    success_rate: float | None

    mean_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    p99_latency_ms: float | None


@dataclass(frozen=True)
class LLMMetrics:
    """Aggregated LLM execution metrics."""

    total_requests: int
    total_attempts: int
    retry_attempts: int
    failed_requests: int
    failed_attempts: int

    reported_tokens: int
    requests_with_usage: int

    request_success_rate: float | None


@dataclass(frozen=True)
class ToolMetrics:
    """Aggregated tool execution metrics."""

    total_calls: int
    failed_calls: int
    success_rate: float | None


@dataclass(frozen=True)
class TraceAnalytics:
    """Combined analytics across execution traces."""

    total_traces: int

    http: HTTPMetrics
    llm: LLMMetrics
    tools: ToolMetrics


def calculate_percentile(
    values: list[float],
    percentile: float,
) -> float | None:
    """Calculate a percentile using linear interpolation."""

    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100")

    if not values:
        return None

    if any(not math.isfinite(v) for v in values):
        raise ValueError("All values must be finite")

    sorted_values = sorted(values)
    frac_pos = (len(sorted_values) - 1) * (percentile / 100)
    lower = math.floor(frac_pos)
    upper = math.ceil(frac_pos)

    if lower == upper:
        return sorted_values[lower]

    weight = frac_pos - lower

    return sorted_values[lower] + weight * (sorted_values[upper] - sorted_values[lower])


def get_spans_by_name(
    trace: dict[str, Any],
    name: str,
) -> list[dict[str, Any]]:
    """Return all spans matching the specified name."""

    spans = trace.get("spans", [])
    return [s for s in spans if s.get("name") == name]


def get_http_span(
    trace: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the root HTTP request span, if available."""
    spans = get_spans_by_name(trace, "http_request")

    return next(
        (s for s in spans if s["parent_span_id"] is None),
        None,
    )


def safe_rate(
    numerator: int,
    denominator: int,
) -> float | None:
    """Calculate a rate when observations are available."""
    return None if denominator == 0 else numerator / denominator


def summarize_traces(
    traces: Iterable[dict[str, Any]],
) -> TraceAnalytics:
    """Aggregate HTTP, LLM and tool metrics across traces."""

    total_traces = 0

    # HTTP metrics
    http_requests = 0
    http_successes = 0
    http_failures = 0
    http_latencies: list[float] = []

    # LLM metrics
    llm_requests = 0
    llm_attempts = 0
    llm_retries = 0
    llm_failed_requests = 0
    llm_failed_attempts = 0
    reported_tokens = 0
    requests_with_usage = 0

    # Tool metrics
    tool_calls = 0
    failed_tool_calls = 0

    for trace in traces:
        total_traces += 1

        # ====================================================
        # HTTP metrics
        # ====================================================
        http_span = get_http_span(trace)

        if http_span is not None:
            http_requests += 1
            duration = http_span.get("duration_ms")

            if duration is not None:
                http_latencies.append(duration)
            http_success = http_span.get("attributes", {}).get("http_success")
            if http_success is True:
                http_successes += 1
            elif http_success is False:
                http_failures += 1

        # ====================================================
        # LLM request metrics
        # ====================================================

        for request in get_spans_by_name(trace, "llm_request"):
            llm_requests += 1
            success = request.get("success")
            if not success:
                llm_failed_requests += 1
            attributes = request.get("attributes", {})
            total_tokens = attributes.get("total_tokens")
            if total_tokens is not None:
                reported_tokens += total_tokens
                requests_with_usage += 1

        # ====================================================
        # LLM attempt metrics
        # ====================================================
        for attempt in get_spans_by_name(trace, "llm_attempt"):
            llm_attempts += 1

            if not attempt["success"]:
                llm_failed_attempts += 1

            attributes = attempt.get("attributes", {})
            attempt_number = attributes.get("attempt_number", 1)

            if attempt_number > 1:
                llm_retries += 1

        # ====================================================
        # Tool execution metrics
        # ====================================================
        for execution in get_spans_by_name(trace, "tool_execution"):
            tool_calls += 1
            success = execution.get("success")
            if not success:
                failed_tool_calls += 1

    # ====================================================
    # HTTP analytics
    # ====================================================

    classified_requests = http_successes + http_failures

    http_metrics = HTTPMetrics(
        total_requests=http_requests,
        successful_requests=http_successes,
        failed_requests=http_failures,
        success_rate=safe_rate(http_successes, classified_requests),
        mean_latency_ms=mean(http_latencies) if http_latencies else None,
        p50_latency_ms=calculate_percentile(http_latencies, 50),
        p95_latency_ms=calculate_percentile(http_latencies, 95),
        p99_latency_ms=calculate_percentile(http_latencies, 99),
    )

    # ====================================================
    # LLM analytics
    # ====================================================

    llm_metrics = LLMMetrics(
        total_requests=llm_requests,
        total_attempts=llm_attempts,
        retry_attempts=llm_retries,
        failed_requests=llm_failed_requests,
        failed_attempts=llm_failed_attempts,
        reported_tokens=reported_tokens,
        requests_with_usage=requests_with_usage,
        request_success_rate=safe_rate(
            llm_requests - llm_failed_requests,
            llm_requests,
        ),
    )

    # ====================================================
    # Tool analytics
    # ====================================================

    tool_metrics = ToolMetrics(
        total_calls=tool_calls,
        failed_calls=failed_tool_calls,
        success_rate=safe_rate(
            tool_calls - failed_tool_calls,
            tool_calls,
        ),
    )

    # ====================================================
    # Combined analytics
    # ====================================================

    return TraceAnalytics(
        total_traces=total_traces,
        http=http_metrics,
        llm=llm_metrics,
        tools=tool_metrics,
    )