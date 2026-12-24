from dataclasses import dataclass
from typing import Any

from openai.types.responses import Response

from financial_research_copilot.exceptions import (
    AgentExecutionLimitError,
    InvalidInputError,
    ResponseValidationError,
)
from financial_research_copilot.generation.llm_client import (
    continue_tool_response,
    generate_tool_response,
)
from financial_research_copilot.observability.tracing import (
    start_span,
)
from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
    execute_tool_calls,
)
from financial_research_copilot.tools.tool_call import (
    extract_tool_calls,
)


@dataclass(frozen=True)
class AgentResponse:
    """Final response and execution history of the agent."""

    answer: str
    response_id: str
    iterations: int
    tool_results: list[ToolExecutionResult]


def run_agent(
    question: str,
    max_iterations: int = 5,
    max_tool_calls: int = 10,
) -> AgentResponse:
    """Run an iterative financial research agent."""

    if max_iterations < 0:
        raise InvalidInputError("max iterations can not be negative")
    if max_tool_calls < 0:
        raise InvalidInputError("max tool calls can not be negative")
    if not question.strip():
        raise InvalidInputError("question can not be blank")

    tool_results: list[ToolExecutionResult] = []
    iterations = 0

    attributes: dict[str, Any] = {
        "max_iterations": max_iterations,
        "max_tool_calls": max_tool_calls,
    }

    with start_span("agent_execution", attributes):
        try:
            response = generate_tool_response(question)

            while True:
                validate_agent_response(response)

                tool_calls = extract_tool_calls(response)

                if not tool_calls:
                    if not response.output_text.strip():
                        raise ResponseValidationError("Agent returned an empty answer")

                    return AgentResponse(
                        answer=response.output_text,
                        response_id=response.id,
                        iterations=iterations,
                        tool_results=tool_results,
                    )

                if iterations >= max_iterations:
                    raise AgentExecutionLimitError(
                        "Tool calling iteration limit exhausted"
                    )

                if len(tool_results) + len(tool_calls) > max_tool_calls:
                    raise AgentExecutionLimitError("Total tool-call budget exhausted")

                iteration_attributes: dict[str, Any] = {
                    "iteration_number": iterations + 1,
                    "tool_call_count": len(tool_calls),
                    "tool_failure_count": None,
                }
                with start_span("agent_iteration", iteration_attributes):
                    current_results = execute_tool_calls(tool_calls)
                    iteration_attributes["tool_failure_count"] = sum(
                        not result.success for result in current_results
                    )
                    tool_results.extend(current_results)
                    iterations += 1
                    response = continue_tool_response(response.id, current_results)
        finally:
            attributes["iterations"] = iterations
            attributes["tool_call_count"] = len(tool_results)
            attributes["tool_failure_count"] = sum(
                not result.success for result in tool_results
            )


def validate_agent_response(response: Response) -> None:
    """Ensure the LLM response is complete before processing."""
    if response.status != "completed":
        raise ResponseValidationError(f"Unexpected response status: {response.status}")
