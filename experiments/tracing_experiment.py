import time

from financial_research_copilot.observability.tracing import (
    Trace,
    start_span,
    start_trace,
)


def simulate_agent() -> None:
    """Simulate a financial research agent."""

    with start_span("agent_execution"):
        with start_span(
            "llm_generation",
            attributes={"model": "test-model"},
        ):
            time.sleep(0.2)

        with start_span("filing_search"):
            with start_span("query_embedding"):
                time.sleep(0.1)

            with start_span("vector_search", attributes={"k": 3}):
                time.sleep(0.05)

        try:
            with start_span("calculator"):
                time.sleep(0.02)
                raise ValueError("Invalid calculation")

        except ValueError:
            with start_span("calculator_retry"):
                time.sleep(0.03)

        with start_span("llm_continuation"):
            time.sleep(0.15)


def print_trace(trace: Trace) -> None:
    """Print completed spans in execution completion order."""

    print(f"\nTrace ID: {trace.trace_id}")
    print(f"Total spans: {len(trace.spans)}")

    print("-" * 90)

    for span in trace.spans:
        # TODO 1:
        # Extract the first eight characters of span.span_id.
        span_id = span.span_id[:8]

        # TODO 2:
        # Extract the first eight characters of parent_span_id.
        # Use "ROOT" if parent_span_id is None.
        parent_id = "ROOT" if span.parent_span_id is None else span.parent_span_id[:8]

        # TODO 3:
        # Set status to "OK" if successful or "ERROR" otherwise.
        status = "OK" if span.success else "ERROR"

        # TODO 4:
        # Print the formatted span information.
        print(
            f"{span.name:<22} "
            f"span={span_id:<8} "
            f"parent={parent_id:<8} "
            f"{span.duration_ms:>8.2f} ms "
            f"{status:<6} "
            f"{span.error_type or ''}"
        )


def main() -> None:
    with start_trace() as trace:
        simulate_agent()

    print_trace(trace)


if __name__ == "__main__":
    main()
