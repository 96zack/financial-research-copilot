from collections import defaultdict

from dotenv import load_dotenv

from financial_research_copilot.agents.financial_agent import (
    run_agent,
)
from financial_research_copilot.observability.tracing import (
    Span,
    Trace,
    start_trace,
)


def print_trace_tree(trace: Trace) -> None:
    """Display spans as a hierarchical execution tree."""

    children: dict[str | None, list[Span]] = defaultdict(list)

    for span in trace.spans:
        children[span.parent_span_id].append(span)

    def print_children(
        parent_id: str | None,
        depth: int = 0,
    ) -> None:
        for span in children.get(parent_id, []):
            indent = "    " * depth
            status = "OK" if span.success else "ERROR"

            label = span.name

            if span.name == "tool_execution":
                label += f" ({span.attributes.get('tool_name')})"

            elif span.name == "agent_iteration":
                label += f" #{span.attributes.get('iteration_number')}"

            elif span.name == "llm_request":
                label += f" ({span.attributes.get('operation')})"

            elif span.name == "llm_attempt":
                label += f" #{span.attributes.get('attempt_number')}"

            print(f"{indent}{label} | {span.duration_ms:.2f} ms | {status}")

            print_children(span.span_id, depth + 1)

    print(f"\nTrace ID: {trace.trace_id}")
    print(f"Total spans: {len(trace.spans)}")

    print_children(None)


def print_trace_summary(trace: Trace) -> None:
    """Summarize agent execution and LLM resource usage."""

    # 1. Find the agent execution span.
    agent = next(span for span in trace.spans if span.name == "agent_execution")

    # 2. Extract logical LLM requests.
    requests = [span for span in trace.spans if span.name == "llm_request"]

    # 3. Extract individual LLM attempts.
    attempts = [span for span in trace.spans if span.name == "llm_attempt"]

    # 4. Extract tool executions.
    tools = [span for span in trace.spans if span.name == "tool_execution"]

    # 5. Calculate total reported token usage.
    total_tokens = sum(
        span.attributes["total_tokens"]
        for span in requests
        if span.attributes.get("total_tokens") is not None
    )

    # 6. Count failed tool executions.
    failed_tools = sum(1 for span in tools if not span.success)

    # 7. Count failed LLM attempts.
    failed_attempts = sum(1 for span in attempts if not span.success)

    print("\n=== Agent Summary ===")

    print(f"Success: {agent.success}")
    print(f"Total latency: {agent.duration_ms:.2f} ms")
    print(f"Iterations: {agent.attributes['iterations']}")
    print(f"Tool calls: {len(tools)}")
    print(f"Failed tools: {failed_tools}")

    print("\n=== LLM Summary ===")

    print(f"LLM requests: {len(requests)}")
    print(f"LLM attempts: {len(attempts)}")
    print(f"Failed attempts: {failed_attempts}")
    print(f"Reported tokens: {total_tokens}")


def main() -> None:
    load_dotenv()

    question = (
        "Find Apple's total gross margin percentages "
        "for fiscal 2025 and fiscal 2026 using the indexed "
        "SEC filing. Calculate the relative percentage "
        "change using the calculator tool."
    )

    with start_trace() as trace:
        response = run_agent(
            question=question,
            max_iterations=5,
            max_tool_calls=10,
        )

    print("\n=== Final Answer ===")
    print(response.answer)

    print("\n=== Execution Tree ===")
    print_trace_tree(trace)

    print_trace_summary(trace)


if __name__ == "__main__":
    main()
