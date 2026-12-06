import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, Tool


def create_server_parameters() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "financial_research_copilot.mcp_server.server",
        ],
    )


@asynccontextmanager
async def open_mcp_session() -> AsyncIterator[ClientSession]:
    server_params = create_server_parameters()

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def discover_tools() -> list[Tool]:
    async with open_mcp_session() as session:
        result = await session.list_tools()

    return result.tools


async def call_mcp_tool(
    name: str,
    arguments: dict[str, Any],
) -> CallToolResult:
    async with open_mcp_session() as session:
        return await session.call_tool(
            name,
            arguments=arguments,
        )


async def main() -> None:
    tools = await discover_tools()

    for tool in tools:
        print(tool.name)

    result = await call_mcp_tool(
        name="calculate_percentage_change",
        arguments={
            "old_value": 391,
            "new_value": 416,
        },
    )

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
