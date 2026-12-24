import time
from pathlib import Path

from financial_research_copilot.observability.trace_store import (
    iter_traces,
    try_save_trace,
)
from financial_research_copilot.observability.tracing import (
    start_span,
    start_trace,
)

TRACE_PATH = Path("data/traces/experiment.jsonl")


def simulate_agent_execution() -> None:
    """Simulate an agent execution with a recoverable failure."""

    with start_trace() as trace:
        with start_span("agent_execution"):
            with start_span("llm_request"):
                time.sleep(0.1)

            with start_span("filing_search"):
                time.sleep(0.05)

            try:
                with start_span("calculator"):
                    time.sleep(0.02)
                    raise ValueError("Invalid calculation")
            except ValueError:
                pass

            with start_span("calculator_retry"):
                time.sleep(0.03)

            with start_span("llm_continuation"):
                time.sleep(0.1)

    saved = try_save_trace(trace, TRACE_PATH)

    print(f"Trace ID: {trace.trace_id}")
    print(f"Spans: {len(trace.spans)}")
    print(f"Saved: {saved}")


def inspect_saved_traces() -> None:
    """Inspect previously persisted execution traces."""

    print("\n=== Stored Traces ===")

    trace_count = 0
    span_count = 0
    failed_span_count = 0

    for trace in iter_traces(TRACE_PATH):
        trace_count += 1

        spans = trace["spans"]

        failures = [span for span in spans if not span["success"]]

        span_count += len(spans)
        failed_span_count += len(failures)

        print(
            f"Trace={trace['trace_id'][:8]} Spans={len(spans)} Failures={len(failures)}"
        )

    print("\n=== Storage Summary ===")
    print(f"Total traces: {trace_count}")
    print(f"Total spans: {span_count}")
    print(f"Failed spans: {failed_span_count}")
    print(f"File size: {TRACE_PATH.stat().st_size} bytes")


def main() -> None:
    simulate_agent_execution()
    inspect_saved_traces()


if __name__ == "__main__":
    main()
