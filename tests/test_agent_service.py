from unittest.mock import Mock

import pytest

from financial_research_copilot.agents.financial_agent import (
    AgentResponse as InternalAgentResponse,
)
from financial_research_copilot.api.schemas import AgentResponse
from financial_research_copilot.exceptions import (
    AgentExecutionLimitError,
    InvalidInputError,
    LLMRequestError,
)
from financial_research_copilot.services import agent_service
from financial_research_copilot.tools.executor import ToolExecutionResult


@pytest.fixture
def mock_agent(monkeypatch):
    internal_response = InternalAgentResponse(
        answer="The percentage change is 20%.",
        response_id="resp_internal_001",
        iterations=1,
        tool_results=[
            ToolExecutionResult(
                call_id="call_internal_001",
                name="calculate_percentage_change",
                success=True,
                output=20.0,
            )
        ],
    )

    agent = Mock(return_value=internal_response)

    monkeypatch.setattr(agent_service, "run_agent", agent)

    return agent


def test_agent_service_returns_api_response(mock_agent):
    response = agent_service.run_agent_service("Calculate growth")

    assert isinstance(response, AgentResponse)


def test_agent_service_forwards_default_limits(mock_agent):
    agent_service.run_agent_service("Calculate growth")

    mock_agent.assert_called_once_with(
        question="Calculate growth",
        max_iterations=5,
        max_tool_calls=10,
    )


@pytest.mark.parametrize(
    "max_iterations,max_tool_calls",
    [(0, 0), (2, 4), (10, 20)],
)
def test_agent_service_forwards_custom_limits(
    mock_agent,
    max_iterations,
    max_tool_calls,
):
    agent_service.run_agent_service(
        question="Calculate growth",
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    mock_agent.assert_called_once_with(
        question="Calculate growth",
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )


def test_agent_service_maps_response(mock_agent):
    response = agent_service.run_agent_service("Calculate growth")

    assert response.answer == "The percentage change is 20%."
    assert response.iterations == 1
    assert response.tool_calls == 1

    result = response.tool_results[0]

    assert result.name == "calculate_percentage_change"
    assert result.success is True
    assert result.output == 20.0
    assert result.error_type is None
    assert result.error_message is None


def test_agent_service_handles_direct_answer(mock_agent):
    mock_agent.return_value = InternalAgentResponse(
        answer="Gross margin measures gross profitability.",
        response_id="resp_internal_002",
        iterations=0,
        tool_results=[],
    )

    response = agent_service.run_agent_service("Explain gross margin")

    assert response.iterations == 0
    assert response.tool_calls == 0
    assert response.tool_results == []


def test_agent_service_preserves_tool_order(mock_agent):
    mock_agent.return_value = InternalAgentResponse(
        answer="Financial research answer",
        response_id="resp_internal_003",
        iterations=1,
        tool_results=[
            ToolExecutionResult(
                call_id="call_001",
                name="search_filings",
                success=True,
                output=[{"text": "Apple revenue"}],
            ),
            ToolExecutionResult(
                call_id="call_002",
                name="get_latest_filing",
                success=True,
                output={"form": "10-K"},
            ),
        ],
    )

    response = agent_service.run_agent_service("Research Apple")

    assert response.iterations == 1
    assert response.tool_calls == 2

    assert [result.name for result in response.tool_results] == [
        "search_filings",
        "get_latest_filing",
    ]

    assert response.tool_results[0].output == [{"text": "Apple revenue"}]
    assert response.tool_results[1].output == {"form": "10-K"}


def test_agent_service_excludes_internal_identifiers(mock_agent):
    response = agent_service.run_agent_service("Calculate growth")

    payload = response.model_dump(mode="json")

    assert "response_id" not in payload
    assert "call_id" not in payload["tool_results"][0]

    serialized = response.model_dump_json()

    assert "resp_internal_001" not in serialized
    assert "call_internal_001" not in serialized


def test_agent_service_sanitizes_tool_failure(mock_agent):
    mock_agent.return_value = InternalAgentResponse(
        answer="Unable to complete the calculation.",
        response_id="resp_internal_004",
        iterations=1,
        tool_results=[
            ToolExecutionResult(
                call_id="call_001",
                name="calculate_percentage_change",
                success=False,
                error_type="InvalidInputError",
                error_message="Internal detail: /private/config",
            ),
        ],
    )

    response = agent_service.run_agent_service("Calculate growth")

    assert response.tool_calls == 1

    result = response.tool_results[0]

    assert result.success is False
    assert result.output is None
    assert result.error_type == "InvalidInputError"
    assert result.error_message == "Tool execution failed."

    assert "/private/config" not in response.model_dump_json()


def test_agent_service_counts_failed_tool_calls(mock_agent):
    mock_agent.return_value = InternalAgentResponse(
        answer="Partial research result",
        response_id="resp_internal_005",
        iterations=2,
        tool_results=[
            ToolExecutionResult(
                call_id="call_001",
                name="search_filings",
                success=True,
                output=[{"text": "Apple revenue"}],
            ),
            ToolExecutionResult(
                call_id="call_002",
                name="calculate_percentage_change",
                success=False,
                error_type="InvalidInputError",
                error_message="Old value is zero",
            ),
        ],
    )

    response = agent_service.run_agent_service("Research growth")

    assert response.tool_calls == 2
    assert response.tool_results[0].success is True
    assert response.tool_results[1].success is False


@pytest.mark.parametrize(
    "error_class",
    [
        InvalidInputError,
        LLMRequestError,
        AgentExecutionLimitError,
    ],
)
def test_agent_service_propagates_domain_errors(
    mock_agent,
    error_class,
):
    mock_agent.side_effect = error_class("Example error")

    with pytest.raises(error_class):
        agent_service.run_agent_service("Research Apple")
