import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from financial_research_copilot.mcp_server import client


@pytest.fixture
def mock_connection(monkeypatch):
    session = MagicMock()
    session.initialize = AsyncMock()
    session.list_tools = AsyncMock()
    session.call_tool = AsyncMock()

    read_stream = MagicMock()
    write_stream = MagicMock()

    transport_context = MagicMock()
    transport_context.__aenter__.return_value = (
        read_stream,
        write_stream,
    )
    transport_context.__aexit__.return_value = False

    session_context = MagicMock()
    session_context.__aenter__.return_value = session
    session_context.__aexit__.return_value = False

    mock_stdio = MagicMock(return_value=transport_context)
    mock_client_session = MagicMock(return_value=session_context)

    monkeypatch.setattr(client, "stdio_client", mock_stdio)
    monkeypatch.setattr(client, "ClientSession", mock_client_session)

    return SimpleNamespace(
        session=session,
        transport_context=transport_context,
        session_context=session_context,
        mock_stdio=mock_stdio,
        mock_client_session=mock_client_session,
        read_stream=read_stream,
        write_stream=write_stream,
    )


def test_create_server_parameters():
    params = client.create_server_parameters()

    assert params.command == sys.executable
    assert params.args == [
        "-m",
        "financial_research_copilot.mcp_server.server",
    ]


def test_discover_tools(mock_connection):
    expected = [
        SimpleNamespace(name="search_filings"),
        SimpleNamespace(name="get_latest_filing"),
    ]

    mock_connection.session.list_tools.return_value = SimpleNamespace(tools=expected)

    result = asyncio.run(client.discover_tools())

    assert result == expected

    mock_connection.session.initialize.assert_awaited_once()
    mock_connection.session.list_tools.assert_awaited_once()


def test_discover_empty_tools(mock_connection):
    mock_connection.session.list_tools.return_value = SimpleNamespace(tools=[])

    assert asyncio.run(client.discover_tools()) == []


def test_call_mcp_tool(mock_connection):
    expected = SimpleNamespace(
        structuredContent={"result": 20.0},
        isError=False,
    )

    mock_connection.session.call_tool.return_value = expected

    arguments = {
        "old_value": 100,
        "new_value": 120,
    }

    result = asyncio.run(
        client.call_mcp_tool(
            "calculate_percentage_change",
            arguments,
        )
    )

    assert result is expected

    mock_connection.session.initialize.assert_awaited_once()

    mock_connection.session.call_tool.assert_awaited_once_with(
        "calculate_percentage_change",
        arguments=arguments,
    )


def test_call_mcp_tool_preserves_error(mock_connection):
    expected = SimpleNamespace(
        content=[],
        isError=True,
    )

    mock_connection.session.call_tool.return_value = expected

    result = asyncio.run(
        client.call_mcp_tool(
            "calculate_percentage_change",
            {"old_value": 0, "new_value": 100},
        )
    )

    assert result is expected
    assert result.isError is True


def test_session_receives_transport_streams(mock_connection):
    mock_connection.session.list_tools.return_value = SimpleNamespace(tools=[])

    asyncio.run(client.discover_tools())

    mock_connection.mock_client_session.assert_called_once_with(
        mock_connection.read_stream,
        mock_connection.write_stream,
    )


def test_connection_cleanup_on_success(mock_connection):
    mock_connection.session.list_tools.return_value = SimpleNamespace(tools=[])

    asyncio.run(client.discover_tools())

    mock_connection.session_context.__aexit__.assert_awaited_once()
    mock_connection.transport_context.__aexit__.assert_awaited_once()


def test_connection_cleanup_on_failure(mock_connection):
    mock_connection.session.call_tool.side_effect = RuntimeError("Connection failed")

    with pytest.raises(RuntimeError, match="Connection failed"):
        asyncio.run(client.call_mcp_tool("search_filings", {}))

    mock_connection.session_context.__aexit__.assert_awaited_once()
    mock_connection.transport_context.__aexit__.assert_awaited_once()


def test_initialization_failure_prevents_tool_execution(
    mock_connection,
):
    mock_connection.session.initialize.side_effect = RuntimeError(
        "Initialization failed"
    )

    with pytest.raises(RuntimeError, match="Initialization failed"):
        asyncio.run(client.call_mcp_tool("search_filings", {}))

    mock_connection.session.call_tool.assert_not_called()

    mock_connection.session_context.__aexit__.assert_awaited_once()
    mock_connection.transport_context.__aexit__.assert_awaited_once()


def test_initialization_precedes_tool_execution(mock_connection):
    events = []

    async def initialize():
        events.append("initialize")

    async def call_tool(*args, **kwargs):
        events.append("call_tool")
        return SimpleNamespace(isError=False)

    mock_connection.session.initialize.side_effect = initialize
    mock_connection.session.call_tool.side_effect = call_tool

    asyncio.run(client.call_mcp_tool("search_filings", {}))

    assert events == ["initialize", "call_tool"]


def test_persistent_session_reuse(mock_connection):
    mock_connection.session.list_tools.return_value = SimpleNamespace(tools=[])
    mock_connection.session.call_tool.return_value = SimpleNamespace(isError=False)

    async def run():
        async with client.open_mcp_session() as session:
            await session.list_tools()
            await session.call_tool("search_filings", {})
            await session.call_tool("get_latest_filing", {})

    asyncio.run(run())

    mock_connection.mock_stdio.assert_called_once()
    mock_connection.mock_client_session.assert_called_once()
    mock_connection.session.initialize.assert_awaited_once()
    mock_connection.session.list_tools.assert_awaited_once()

    assert mock_connection.session.call_tool.await_count == 2

    mock_connection.session_context.__aexit__.assert_awaited_once()
    mock_connection.transport_context.__aexit__.assert_awaited_once()


def test_persistent_session_cleanup_on_caller_failure(
    mock_connection,
):
    async def run():
        async with client.open_mcp_session():
            raise RuntimeError("Caller failed")

    with pytest.raises(RuntimeError, match="Caller failed"):
        asyncio.run(run())

    mock_connection.session_context.__aexit__.assert_awaited_once()
    mock_connection.transport_context.__aexit__.assert_awaited_once()


TOOL_CALLS = [
    (
        "calculator",
        "calculate_percentage_change",
        {"old_value": 391, "new_value": 416},
    ),
    (
        "filing_metadata",
        "get_latest_filing",
        {"cik": "320193", "form_type": "10-K"},
    ),
    (
        "filing_search",
        "search_filings",
        {"query": "Apple gross margin percentage 2026", "k": 3},
    ),
    (
        "repeated_search",
        "search_filings",
        {"query": "Apple supply chain risks", "k": 3},
    ),
    (
        "business_validation",
        "calculate_percentage_change",
        {"old_value": 0, "new_value": 100},
    ),
    (
        "schema_validation",
        "search_filings",
        {"query": "gross margin", "k": 11},
    ),
    (
        "recovery_after_failure",
        "calculate_percentage_change",
        {"old_value": 100, "new_value": 120},
    ),
]
