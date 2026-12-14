# Model Context Protocol Integration

## Overview

The Financial Research Copilot exposes reusable financial
research functions through the Model Context Protocol (MCP).

MCP provides a standardized interface for discovering
and executing tools from external AI applications.

The implementation includes a FastMCP server and an
asynchronous MCP client.

## Architecture

```mermaid
flowchart LR
    CLIENT[MCP Client] <-->|stdio| SERVER[FastMCP Server]

    SERVER --> CALC[Financial Calculator]
    SERVER --> SEARCH[Semantic Filing Search]
    SERVER --> SEC[SEC Filing Metadata]

    SEARCH --> MODEL[Cached Embedding Model]
    SEARCH --> STORE[Persistent Vector Store]

    AGENT[Financial Research Agent] --> REG[Internal Tool Registry]

    REG --> CALC
    REG --> SEARCH
    REG --> SEC
```

The MCP interface and internal agent registry reuse the
same underlying financial research functions.

The agent does not currently invoke tools through MCP.

## Supported Tools

| Tool | Description |
|---|---|
| `calculate_percentage_change` | Calculates relative percentage changes |
| `search_filings` | Retrieves relevant financial evidence |
| `get_latest_filing` | Retrieves SEC filing metadata |

## MCP Server

The server uses FastMCP to register financial research
functions and generate tool schemas.

### Responsibilities

- Tool registration.
- Tool discovery.
- Schema generation.
- Input validation.
- Business logic delegation.
- Structured tool responses.
- Error reporting.

The server uses stdio transport for local communication.

Protocol messages use standard output. Application logging
must not interfere with the protocol message stream.

### Start the Server

```bash
uv run python -m financial_research_copilot.mcp_server.server
```

A stdio server is normally launched by a compatible MCP
client rather than accessed through a browser.

## MCP Client

The asynchronous MCP client manages the server connection
and session lifecycle.

### Responsibilities

- Establish the client-server connection.
- Initialize the MCP session.
- Discover available tools.
- Submit tool execution requests.
- Process structured responses.
- Release session resources on exit.

### Run the Client

```bash
uv run python -m financial_research_copilot.mcp_server.client
```

## Persistent Sessions

Persistent sessions allow multiple tool calls to reuse
the same initialized server process.

This avoids repeatedly initializing embedding models
and retrieval resources.

### Example

```python
import asyncio

from financial_research_copilot.mcp_server.client import (
    open_mcp_session,
)


async def main():
    async with open_mcp_session() as session:
        tools = await session.list_tools()

        print(tools)

        result = await session.call_tool(
            "calculate_percentage_change",
            arguments={
                "old_value": 100,
                "new_value": 120,
            },
        )

        print(result.structuredContent)


asyncio.run(main())
```

The expected numerical calculation is a 20% relative
increase.

The asynchronous context manager ensures that session
resources are released when execution completes.

## Tool Validation

Tool validation is implemented at two levels.

### Schema-Level Validation

Validates the structure and types of supplied arguments
against the registered tool schema.

### Business-Level Validation

Validates domain-specific requirements that cannot be
fully represented through basic argument types.

Examples include:

- Rejecting invalid percentage-change denominators.
- Rejecting empty financial research questions.
- Enforcing valid retrieval parameter ranges.
- Handling unavailable retrieval resources.

## Error Handling

Tool-level failures are reported through structured
MCP responses.

The client can continue executing subsequent tool
requests after supported validation or business-level
failures.

A failed financial calculation does not necessarily
require restarting the entire MCP session.

Transport-level failures and server termination require
separate connection recovery mechanisms.

## Integration Experiment

Run the integration experiment:

```bash
uv run python -m experiments.mcp_experiment
```

The experiment covers tool discovery, calculation,
SEC metadata retrieval, semantic search, validation,
resource reuse, and failure recovery.

### Observed Results

All seven integration scenarios behaved as expected.

| Operation | Observed Latency |
|---|---:|
| Server initialization | 2,511.49 ms |
| Calculator | 2.57 ms |
| SEC metadata retrieval | 127.66 ms |
| Cold semantic search | 761.91 ms |
| Warm semantic search | 29.42 ms |

Persistent sessions enabled model and retrieval resource
reuse.

The observed warm search was approximately 25.9 times
faster than the cold search, although the two searches
used different queries.

See [Evaluation and Performance](evaluation.md) for
evaluation methodology and limitations.

## Current Integration Boundary

The application currently supports two tool execution paths:

1. Internal agent tool registry.
2. Standalone MCP server and client.

Both paths share financial business logic, but they
do not share the same orchestration mechanism.

This separation enables MCP integration to be developed
without replacing the existing financial research agent.

## Future Agent Integration

The planned architecture will allow the agent to discover
and execute tools through an MCP client.

```mermaid
flowchart LR
    AGENT[Financial Research Agent]
    AGENT --> ADAPTER[MCP Tool Adapter]
    ADAPTER --> CLIENT[Persistent MCP Client]
    CLIENT --> SERVER[MCP Server]
    SERVER --> TOOLS[Financial Research Tools]
```

Planned implementation areas include:

- Dynamic MCP tool discovery.
- Conversion of MCP schemas into LLM tool definitions.
- Persistent session management.
- MCP tool execution adapters.
- Structured response normalization.
- Connection timeouts and recovery.
- Integration with agent execution limits.
- Request-level tracing across MCP tool calls.
- Evaluation of internal versus MCP-based execution.

## Security Considerations

The current MCP implementation uses local stdio transport.

The REST API authentication mechanism does not automatically
protect the standalone MCP server.

MCP access is currently controlled through local process
and operating-system access boundaries.

Remote MCP deployment would require additional authentication,
authorization, transport security, and resource controls.

## Current Limitations

- Local stdio transport only.
- No remote MCP authentication.
- No agent-driven MCP tool execution.
- No automatic transport-level reconnection.
- Limited integration evaluation coverage.
- No persistent request-level MCP tracing.