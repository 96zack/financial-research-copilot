from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from openai import APIConnectionError

from financial_research_copilot.exceptions import LLMRequestError
from financial_research_copilot.generation.llm_client import (
    execute_llm_request,
)
from financial_research_copilot.observability.metrics import (
    ModelPricing,
)
from financial_research_copilot.observability.tracing import (
    Trace,
    start_trace,
)


def make_response() -> SimpleNamespace:
    return SimpleNamespace(
        output_text="Simulated financial answer",
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            total_tokens=1200,
        ),
    )


def make_connection_error() -> APIConnectionError:
    return APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/responses",
        )
    )


PRICING = ModelPricing(
    input_cost_per_million=1.0,
    output_cost_per_million=5.0,
)


def print_llm_trace(trace: Trace) -> None:
    """Display request-level and attempt-level tracing information."""

    print(f"\nTrace ID: {trace.trace_id}")

    # 1. Find the logical request span.
    request = next(span for span in trace.spans if span.name == "llm_request")

    # 2. Extract individual attempts.
    attempts = [
        span
        for span in trace.spans
        if span.name == "llm_attempt" and span.parent_span_id == request.span_id
    ]

    # 3. Calculate total duration of individual attempts.
    attempt_duration = sum(span.duration_ms for span in attempts)

    # 4. Calculate time spent outside individual attempts.
    overhead = request.duration_ms - attempt_duration

    print("\n=== Request Summary ===")

    print(f"Model: {request.attributes['model']}")
    print(f"Operation: {request.attributes['operation']}")
    print(f"Success: {request.success}")
    print(f"Error type: {request.error_type}")
    print(f"Attempts: {request.attributes['attempt_count']}")
    print(f"Total duration: {request.duration_ms:.2f} ms")
    print(f"Attempt duration: {attempt_duration:.2f} ms")
    print(f"Overhead: {overhead:.2f} ms")

    print("\n=== Token Usage ===")

    # 5. Extract token usage and estimated cost.
    attributes = request.attributes

    print(f"Input tokens: {attributes.get('input_tokens')}")
    print(f"Output tokens: {attributes.get('output_tokens')}")
    print(f"Total tokens: {attributes.get('total_tokens')}")

    cost = attributes.get("estimated_cost_usd")

    cost_display = f"${cost:.6f}" if cost is not None else "unknown"

    print(f"Estimated cost: {cost_display}")

    print("\n=== Attempt History ===")

    # 6. Display individual attempt information.
    for attempt in attempts:
        number = attempt.attributes["attempt_number"]
        status = "OK" if attempt.success else "ERROR"

        print(
            f"Attempt {number} | "
            f"{status:<6} | "
            f"{attempt.duration_ms:>8.2f} ms | "
            f"{attempt.error_type or ''}"
        )


def run_scenario(name: str, operation: Mock) -> None:
    print("\n" + "=" * 60)
    print(f"Scenario: {name}")
    print("=" * 60)

    with start_trace() as trace:
        try:
            execute_llm_request(
                operation=operation,
                model="test-model",
                operation_name="financial_research",
                max_attempts=3,
                pricing=PRICING,
            )
        except LLMRequestError as error:
            print(f"Request failed: {type(error).__name__}")

    print_llm_trace(trace)


def main() -> None:
    run_scenario(
        "Immediate success",
        Mock(return_value=make_response()),
    )

    run_scenario(
        "Successful recovery",
        Mock(
            side_effect=[
                make_connection_error(),
                make_connection_error(),
                make_response(),
            ]
        ),
    )

    run_scenario(
        "Retry exhaustion",
        Mock(side_effect=make_connection_error()),
    )


if __name__ == "__main__":
    main()
