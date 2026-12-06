import asyncio
from unittest.mock import Mock

import pytest

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.mcp_server import server
from financial_research_copilot.mcp_server.server import (
    calculate_percentage_change,
    mcp,
)


def test_server_name():
    assert mcp.name == "financial-research-copilot"


@pytest.mark.parametrize(
    "old_value, new_value, expected",
    [
        (100, 120, 20.0),
        (100, 80, -20.0),
        (100, 100, 0.0),
        (391, 416, 6.3938618925831205),
    ],
)
def test_calculator_tool(old_value, new_value, expected):
    assert calculate_percentage_change(old_value, new_value) == pytest.approx(expected)


def test_calculator_preserves_validation():
    with pytest.raises(InvalidInputError):
        calculate_percentage_change(0, 100)


def get_registered_tools():
    tools = asyncio.run(mcp.list_tools())
    return {tool.name: tool for tool in tools}


def test_registered_tool_names():
    tools = get_registered_tools()

    assert set(tools) == {
        "calculate_percentage_change",
        "search_filings",
        "get_latest_filing",
    }


def test_calculator_tool_schema():
    schema = get_registered_tools()["calculate_percentage_change"].inputSchema

    assert schema["properties"]["old_value"]["type"] == "number"
    assert schema["properties"]["new_value"]["type"] == "number"
    assert set(schema["required"]) == {"old_value", "new_value"}


def test_search_tool_schema():
    schema = get_registered_tools()["search_filings"].inputSchema
    properties = schema["properties"]

    assert properties["query"]["type"] == "string"
    assert properties["query"]["minLength"] == 1

    assert properties["k"]["type"] == "integer"
    assert properties["k"]["minimum"] == 1
    assert properties["k"]["maximum"] == 10
    assert properties["k"]["default"] == 3

    assert set(schema["required"]) == {"query"}


def test_metadata_tool_schema():
    schema = get_registered_tools()["get_latest_filing"].inputSchema
    properties = schema["properties"]

    assert properties["cik"]["type"] == "string"
    assert properties["cik"]["pattern"] == r"^[0-9]{1,10}$"
    assert set(properties["form_type"]["enum"]) == {"10-K", "10-Q"}
    assert set(schema["required"]) == {"cik", "form_type"}


def test_search_tool_description():
    tool = get_registered_tools()["search_filings"]

    assert "Apple" in tool.description
    assert "10-K" in tool.description


def test_metadata_tool_description():
    tool = get_registered_tools()["get_latest_filing"]

    assert "SEC" in tool.description
    assert "CIK" in tool.description


def test_search_tool_delegation(monkeypatch):
    expected = [
        {
            "text": "Apple gross margin was 48.8%.",
            "score": 0.85,
        }
    ]

    mock_search = Mock(return_value=expected)
    monkeypatch.setattr(server, "search", mock_search)

    result = server.search_filings("gross margin", 5)

    assert result == expected
    mock_search.assert_called_once_with("gross margin", 5)


def test_search_tool_default_k(monkeypatch):
    mock_search = Mock(return_value=[])
    monkeypatch.setattr(server, "search", mock_search)

    server.search_filings("gross margin")

    mock_search.assert_called_once_with("gross margin", 3)


def test_metadata_tool_delegation(monkeypatch):
    expected = {
        "cik": "0000320193",
        "form": "10-K",
        "filing_date": "2026-11-03",
    }

    mock_get_filing = Mock(return_value=expected)
    monkeypatch.setattr(server, "get_filing", mock_get_filing)

    result = server.get_latest_filing("320193", "10-K")

    assert result == expected
    mock_get_filing.assert_called_once_with("320193", "10-K")
