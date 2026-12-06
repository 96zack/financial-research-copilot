import asyncio
import time

from financial_research_copilot.mcp_server.client import (
    open_mcp_session,
)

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


async def main() -> None:
    experiment_start = time.perf_counter()

    async with open_mcp_session() as session:
        initialization_ms = (time.perf_counter() - experiment_start) * 1000

        print(f"Initialization: {initialization_ms:.2f} ms")

        tools = await session.list_tools()

        print("\n=== Discovered tools ===")
        for tool in tools.tools:
            print(tool.name)

        for case_id, name, arguments in TOOL_CALLS:
            start = time.perf_counter()

            result = await session.call_tool(
                name,
                arguments=arguments,
            )

            latency_ms = (time.perf_counter() - start) * 1000

            print(f"\n=== {case_id} ===")
            print(f"Tool: {name}")
            print(f"Latency: {latency_ms:.2f} ms")
            print(f"Is error: {result.isError}")
            print(result.model_dump_json(indent=2))

    total_ms = (time.perf_counter() - experiment_start) * 1000

    print(f"\nTotal experiment time: {total_ms:.2f} ms")


if __name__ == "__main__":
    asyncio.run(main())
