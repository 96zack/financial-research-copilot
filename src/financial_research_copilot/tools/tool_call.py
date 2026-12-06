from dataclasses import dataclass

from openai.types.responses import Response


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


def extract_tool_calls(response: Response) -> list[ToolCall]:
    """Extract function calls from an LLM response."""

    tool_call_list: list[ToolCall] = []

    for r in response.output:
        if r.type == "function_call":
            tool_call = ToolCall(call_id=r.call_id, name=r.name, arguments=r.arguments)
            tool_call_list.append(tool_call)

    return tool_call_list
