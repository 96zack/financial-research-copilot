from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.generation import llm_client
from financial_research_copilot.tools.registry import get_tool_schemas
from tests.factories import make_connection_error


@pytest.fixture
def mock_client(monkeypatch):
    client = Mock()

    monkeypatch.setattr(
        llm_client,
        "create_openai_client",
        lambda: client,
    )

    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    return client


def test_generate_tool_response(mock_client):
    expected_response = SimpleNamespace(
        id="response_123",
        output=[],
        output_text="Test answer",
        usage=None,
    )

    mock_client.responses.create.return_value = expected_response

    result = llm_client.generate_tool_response("Test question")

    assert result is expected_response

    mock_client.responses.create.assert_called_once_with(
        model="test-model",
        instructions=llm_client.TOOL_CALLING_INSTRUCTIONS,
        input="Question:\nTest question",
        tools=get_tool_schemas(),
        tool_choice="auto",
    )


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_generate_tool_response_rejects_empty_question(mock_client, question):
    with pytest.raises(InvalidInputError):
        llm_client.generate_tool_response(question)

    mock_client.responses.create.assert_not_called()


def test_generate_tool_response_retries(mock_client, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)

    expected_response = SimpleNamespace(
        output=[],
        usage=None,
    )

    mock_client.responses.create.side_effect = [
        make_connection_error(),
        expected_response,
    ]

    result = llm_client.generate_tool_response("Test question")

    assert result is expected_response
    assert mock_client.responses.create.call_count == 2
