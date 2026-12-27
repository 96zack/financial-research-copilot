import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from financial_research_copilot.observability.trace_store import (
    get_trace_store_path,
    iter_traces,
)


def find_trace(trace_id: str) -> dict[str, Any] | None:
    """Find a persisted trace by its trace ID."""

    path = get_trace_store_path()

    for trace in iter_traces(path):
        if trace.get("trace_id") == trace_id:
            return trace

    return None


def print_trace_summary(
    trace: dict[str, Any],
    client_latency_ms: float,
) -> None:
    """Display execution history and latency statistics."""

    spans = trace["spans"]

    print("\n=== Execution History ===")

    for span in spans:
        status = "OK" if span["success"] else "ERROR"

        print(
            f"{span['name']:<22} "
            f"{span['duration_ms']:>10.2f} ms "
            f"{status:<6} "
            f"{span['error_type'] or ''}"
        )

    http_span = next(span for span in spans if span["name"] == "http_request")

    llm_spans = [span for span in spans if span["name"] == "llm_request"]

    tool_spans = [span for span in spans if span["name"] == "tool_execution"]

    total_tokens = sum(
        span["attributes"].get("total_tokens") or 0 for span in llm_spans
    )

    total_llm_ms = sum(span["duration_ms"] for span in llm_spans)

    http_duration = http_span["duration_ms"]

    print("\n=== Trace Summary ===")
    print(f"Trace ID: {trace['trace_id']}")
    print(f"Schema version: {trace['schema_version']}")
    print(f"Total spans: {len(spans)}")
    print(f"LLM requests: {len(llm_spans)}")
    print(f"Tool executions: {len(tool_spans)}")
    print(f"Reported tokens: {total_tokens}")

    print("\n=== HTTP Attributes ===")

    for key, value in http_span["attributes"].items():
        print(f"{key}: {value}")

    print("\n=== Latency Analysis ===")
    print(f"Client latency: {client_latency_ms:.2f} ms")
    print(f"HTTP span: {http_duration:.2f} ms")
    print(f"LLM duration: {total_llm_ms:.2f} ms")
    print(f"Client/HTTP difference: {client_latency_ms - http_duration:.2f} ms")

    if http_duration > 0:
        print(f"LLM share: {total_llm_ms / http_duration:.2%}")


def main() -> None:
    load_dotenv()

    api_key = os.getenv("COPILOT_API_KEY")

    if not api_key:
        raise ValueError("COPILOT_API_KEY is missing")

    question = (
        "Search Apple's filing for total gross margin percentages "
        "in FY2025 and FY2026. Use the calculator to determine "
        "the relative percentage change."
    )

    print("=== Sending Agent Request ===")
    print(f"Question: {question}")

    with httpx.Client(
        base_url="http://127.0.0.1:8002",
        timeout=180.0,
    ) as client:
        start = time.perf_counter()

        response = client.post(
            "/v1/agent",
            headers={"X-API-Key": api_key},
            json={
                "question": question,
                "max_iterations": 5,
                "max_tool_calls": 10,
            },
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

    trace_id = response.headers.get("X-Trace-ID")

    print(f"\nHTTP status: {response.status_code}")
    print(f"Trace ID: {trace_id}")
    print(f"Trace store: {get_trace_store_path()}")

    if not trace_id:
        raise RuntimeError("Missing trace ID header")

    if response.is_success:
        print("\n=== Agent Answer ===")
        print(response.json()["answer"])

    trace = find_trace(trace_id)

    if trace is None:
        raise RuntimeError("Persisted trace not found")

    print_trace_summary(trace, elapsed_ms)

    response.raise_for_status()


if __name__ == "__main__":
    main()
