import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.generation import llm_client
from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
)
from financial_research_copilot.tools.registry import get_tool_schemas
from tests.factories import make_connection_error


@pytest.fixture
def mock_client(monkeypatch):
    client = Mock()
    factory = Mock(return_value=client)

    monkeypatch.setattr(
        llm_client,
        "create_openai_client",
        factory,
    )
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    return client, factory


@pytest.fixture
def successful_result():
    return ToolExecutionResult(
        call_id="call_123",
        name="calculate_percentage_change",
        success=True,
        output=20.0,
    )


def test_continue_tool_response(mock_client, successful_result):
    client, factory = mock_client
    expected_response = SimpleNamespace(
        id="resp_456",
        output=[],
        output_text="Revenue increased by 20%.",
    )
    client.responses.create.return_value = expected_response

    response = llm_client.continue_tool_response(
        previous_response_id="resp_123",
        results=[successful_result],
    )

    assert response is expected_response
    factory.assert_called_once()

    client.responses.create.assert_called_once_with(
        model="test-model",
        instructions=llm_client.TOOL_CALLING_INSTRUCTIONS,
        previous_response_id="resp_123",
        input=[
            {
                "type": "function_call_output",
                "call_id": "call_123",
                "output": json.dumps({"success": True, "output": 20.0}),
            }
        ],
        tools=get_tool_schemas(),
        tool_choice="auto",
    )


@pytest.mark.parametrize("response_id", ["", " ", "\n"])
def test_reject_blank_response_id(
    mock_client,
    successful_result,
    response_id,
):
    client, factory = mock_client

    with pytest.raises(InvalidInputError):
        llm_client.continue_tool_response(
            previous_response_id=response_id,
            results=[successful_result],
        )

    factory.assert_not_called()
    client.responses.create.assert_not_called()


def test_reject_empty_results(mock_client):
    client, factory = mock_client

    with pytest.raises(InvalidInputError):
        llm_client.continue_tool_response(
            previous_response_id="resp_123",
            results=[],
        )

    factory.assert_not_called()
    client.responses.create.assert_not_called()


def test_continue_with_failed_tool_result(mock_client):
    client, _ = mock_client

    failed_result = ToolExecutionResult(
        call_id="call_failed",
        name="get_latest_filing",
        success=False,
        error_type="RetrievalError",
        error_message="SEC unavailable",
    )

    llm_client.continue_tool_response(
        previous_response_id="resp_123",
        results=[failed_result],
    )

    kwargs = client.responses.create.call_args.kwargs
    item = kwargs["input"][0]

    assert item["call_id"] == "call_failed"
    assert json.loads(item["output"]) == {
        "success": False,
        "error_type": "RetrievalError",
        "error_message": "SEC unavailable",
    }


def test_continue_with_multiple_results(
    mock_client,
    successful_result,
):
    client, _ = mock_client

    second_result = ToolExecutionResult(
        call_id="call_456",
        name="get_latest_filing",
        success=True,
        output={"filing_date": "2026-11-03"},
    )

    llm_client.continue_tool_response(
        previous_response_id="resp_123",
        results=[successful_result, second_result],
    )

    kwargs = client.responses.create.call_args.kwargs

    assert len(kwargs["input"]) == 2
    assert [item["call_id"] for item in kwargs["input"]] == ["call_123", "call_456"]


def test_continuation_retries(
    mock_client,
    successful_result,
    monkeypatch,
):
    client, _ = mock_client

    expected_response = SimpleNamespace(
        id="resp_456",
        output=[],
        output_text="Revenue increased by 20%.",
    )

    client.responses.create.side_effect = [
        make_connection_error(),
        expected_response,
    ]

    monkeypatch.setattr(
        "financial_research_copilot.generation.retry.time.sleep",
        Mock(),
    )

    response = llm_client.continue_tool_response(
        previous_response_id="resp_123",
        results=[successful_result],
    )

    assert response is expected_response
    assert client.responses.create.call_count == 2

    first_call, second_call = client.responses.create.call_args_list

    assert first_call == second_call


def test_continuation_telemetry(
    mock_client,
    successful_result,
    caplog,
):
    client, _ = mock_client

    client.responses.create.return_value = SimpleNamespace(
        id="resp_456",
        usage=SimpleNamespace(
            input_tokens=500,
            output_tokens=100,
            total_tokens=600,
        ),
    )

    with caplog.at_level("INFO"):
        llm_client.continue_tool_response(
            previous_response_id="resp_123",
            results=[successful_result],
        )

    assert "operation=tool_continuation" in caplog.text
    assert "success=True" in caplog.text
    assert "total_tokens=600" in caplog.text


def test_serialization_failure_before_api_call(mock_client):
    client, factory = mock_client

    invalid_result = ToolExecutionResult(
        call_id="call_123",
        name="test_tool",
        success=True,
        output=float("nan"),
    )

    with pytest.raises(ValueError):
        llm_client.continue_tool_response(
            previous_response_id="resp_123",
            results=[invalid_result],
        )

    factory.assert_not_called()
    client.responses.create.assert_not_called()
