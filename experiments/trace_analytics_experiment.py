from dataclasses import asdict
import json

from dotenv import load_dotenv

from financial_research_copilot.observability.trace_analytics import (
    TraceAnalytics,
    get_http_span,
    safe_rate,
    summarize_traces,
)
from financial_research_copilot.observability.trace_store import (
    get_trace_store_path,
    iter_traces,
)


def format_rate(value: float | None) -> str:
    """Format a rate as a percentage."""

    return f"{value:.2%}" if value is not None else "N/A"


def format_latency(value: float | None) -> str:
    """Format latency in milliseconds."""

    return f"{value:,.2f} ms" if value is not None else "N/A"


def print_analytics(analytics: TraceAnalytics) -> None:
    """Display aggregated operational metrics."""

    http = analytics.http
    llm = analytics.llm
    tools = analytics.tools

    print("\n" + "=" * 60)
    print("FINANCIAL RESEARCH COPILOT — TRACE ANALYTICS")
    print("=" * 60)

    print(f"\nTotal traces: {analytics.total_traces}")

    print("\n=== HTTP Reliability ===")
    print(f"Total requests:       {http.total_requests}")
    print(f"Successful requests:  {http.successful_requests}")
    print(f"Failed requests:      {http.failed_requests}")
    print(f"Success rate:         {format_rate(http.success_rate)}")

    print("\n=== HTTP Latency ===")
    print(f"Mean:                 {format_latency(http.mean_latency_ms)}")
    print(f"P50:                  {format_latency(http.p50_latency_ms)}")
    print(f"P95:                  {format_latency(http.p95_latency_ms)}")
    print(f"P99:                  {format_latency(http.p99_latency_ms)}")

    print("\n=== LLM Reliability ===")
    print(f"Total requests:       {llm.total_requests}")
    print(f"Total attempts:       {llm.total_attempts}")
    print(f"Retry attempts:       {llm.retry_attempts}")
    print(f"Failed requests:      {llm.failed_requests}")
    print(f"Failed attempts:      {llm.failed_attempts}")
    print(f"Request success rate: {format_rate(llm.request_success_rate)}")

    print("\n=== Token Consumption ===")
    print(f"Reported tokens:      {llm.reported_tokens:,}")
    print(f"Requests with usage:  {llm.requests_with_usage}")

    usage_coverage = safe_rate(
        llm.requests_with_usage,
        llm.total_requests,
    )

    print(f"Usage coverage:       {format_rate(usage_coverage)}")

    average_tokens = safe_rate(
        llm.reported_tokens,
        llm.requests_with_usage,
    )

    if average_tokens is not None:
        print(f"Mean reported tokens: {average_tokens:,.2f}")
    else:
        print("Mean reported tokens: N/A")

    print("\n=== Tool Reliability ===")
    print(f"Total calls:          {tools.total_calls}")
    print(f"Failed calls:         {tools.failed_calls}")
    print(f"Success rate:         {format_rate(tools.success_rate)}")


def main() -> None:
    load_dotenv()

    path = get_trace_store_path()

    if not path.is_file():
        raise FileNotFoundError(f"Trace store not found: {path}")

    print(f"Trace store: {path}")
    print(f"File size: {path.stat().st_size:,} bytes")

    analytics = summarize_traces(iter_traces(path))

    print_analytics(analytics)

    print("\n=== Successful Agent Requests Only ===")

    def successful_agent_traces():
        for trace in iter_traces(path):
            http_span = get_http_span(trace)

            if http_span is None:
                continue

            attributes = http_span.get("attributes", {})

            if (
                attributes.get("http_route") == "/v1/agent"
                and attributes.get("http_success") is True
            ):
                yield trace

    agent_analytics = summarize_traces(
        successful_agent_traces()
    )

    print_analytics(agent_analytics)

    print("\n=== Machine-Readable Analytics ===")

    print(
        json.dumps(
            asdict(analytics),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()