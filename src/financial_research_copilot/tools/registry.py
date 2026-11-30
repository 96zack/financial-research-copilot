from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.tools.calculator import (
    calculate_percentage_change,
)
from financial_research_copilot.tools.schemas import (
    PERCENTAGE_CHANGE_TOOL,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: dict[str, Any]
    handler: Callable[..., Any]


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "calculate_percentage_change": ToolSpec(
        name="calculate_percentage_change",
        schema=PERCENTAGE_CHANGE_TOOL,
        handler=calculate_percentage_change,
    ),
}


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return schemas for all registered tools."""
    return [tool.schema for tool in TOOL_REGISTRY.values()]


def get_tool(name: str) -> ToolSpec:
    """Retrieve a registered tool by name."""
    if name not in TOOL_REGISTRY:
        raise InvalidInputError(f"Unknown tool: {name}")

    return TOOL_REGISTRY[name]
