import json
from dataclasses import dataclass
from typing import Any

from jsonschema import ValidationError, validate

from financial_research_copilot.exceptions import CopilotError, InvalidInputError
from financial_research_copilot.observability.tracing import (
    start_span,
)
from financial_research_copilot.tools.registry import ToolSpec, get_tool
from financial_research_copilot.tools.tool_call import ToolCall


@dataclass(frozen=True)
class ToolExecutionResult:
    call_id: str
    name: str
    success: bool
    output: Any = None
    error_type: str | None = None
    error_message: str | None = None


def parse_tool_arguments(arguments: str) -> dict[str, Any]:
    """Parse JSON-encoded tool arguments into a dictionary."""

    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as error:
        raise InvalidInputError("Invalid tool argument JSON") from error

    if not isinstance(parsed, dict):
        raise InvalidInputError("Tool arguments must be a JSON object")

    return parsed


def validate_tool_arguments(
    tool: ToolSpec,
    arguments: dict[str, Any],
) -> None:
    """Validate tool arguments against the registered schema."""

    schema = tool.schema["parameters"]

    try:
        validate(instance=arguments, schema=schema)
    except ValidationError as error:
        raise InvalidInputError(
            f"Invalid arguments for {tool.name}: {error.message}"
        ) from error


def execute_tool_call(call: ToolCall) -> ToolExecutionResult:
    """Validate and execute a registered tool call."""

    attributes = {
        "tool_name": call.name,
        "call_id": call.call_id,
    }

    try:
        with start_span("tool_execution", attributes):
            tool = get_tool(call.name)
            arguments = parse_tool_arguments(call.arguments)
            validate_tool_arguments(tool, arguments)
            result = tool.handler(**arguments)
            return ToolExecutionResult(
                call_id=call.call_id,
                name=call.name,
                success=True,
                output=result,
            )

    except CopilotError as error:
        return ToolExecutionResult(
            call_id=call.call_id,
            name=call.name,
            success=False,
            output=None,
            error_type=type(error).__name__,
            error_message=str(error),
        )


def execute_tool_calls(
    calls: list[ToolCall],
) -> list[ToolExecutionResult]:
    """Execute multiple tool calls and preserve their order."""

    return [execute_tool_call(call) for call in calls]
