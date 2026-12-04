import json
from typing import Any

from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
)


def serialize_tool_result(
    result: ToolExecutionResult,
) -> dict[str, Any]:
    """Convert a tool execution result into a function output item."""

    if result.success:
        payload = {"success": True, "output": result.output}
    else:
        payload = {
            "success": False,
            "error_type": result.error_type,
            "error_message": result.error_message,
        }
    serialized_result = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
    )
    return {
        "type": "function_call_output",
        "call_id": result.call_id,
        "output": serialized_result,
    }


def serialize_tool_results(
    results: list[ToolExecutionResult],
) -> list[dict[str, Any]]:
    """Convert multiple tool results into function output items."""
    return [serialize_tool_result(r) for r in results]
