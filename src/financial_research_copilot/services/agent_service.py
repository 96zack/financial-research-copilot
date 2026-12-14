from financial_research_copilot.agents.financial_agent import run_agent
from financial_research_copilot.api.schemas import (
    AgentResponse,
    ToolResultResponse,
)


def run_agent_service(
    question: str,
    max_iterations: int = 5,
    max_tool_calls: int = 10,
) -> AgentResponse:
    """Execute the financial agent and construct an API response."""
    agent_response = run_agent(
        question=question,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    tool_results = [
        ToolResultResponse(
            name=result.name,
            success=result.success,
            output=result.output,
            error_type=result.error_type,
            error_message=(None if result.success else "Tool execution failed."),
        )
        for result in agent_response.tool_results
    ]

    return AgentResponse(
        answer=agent_response.answer,
        iterations=agent_response.iterations,
        tool_calls=len(tool_results),
        tool_results=tool_results,
    )
