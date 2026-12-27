# Observability

Financial Research Copilot provides request-level execution tracing,
structured LLM telemetry, persistent trace storage and operational analytics.

## Architecture

Tracing is implemented using Python context managers and ContextVar
to maintain execution context across asynchronous requests and
synchronous service calls.

Each trace contains a unique trace ID and a collection of completed spans.

| Span | Responsibility |
|---|---|
| http_request | HTTP request processing |
| agent_execution | Complete agent workflow |
| agent_iteration | Individual agent iteration |
| tool_execution | Registered tool execution |
| llm_request | Logical LLM request |
| llm_attempt | Individual provider request attempt |

Parent span IDs preserve the execution hierarchy.

## Request Correlation

HTTP responses processed by the tracing middleware include an
`X-Trace-ID` header when a response is available.

```http
HTTP/1.1 200 OK
X-Trace-ID: 46ffc5c298a745f08ba901c463caa2c5
```

The trace ID allows individual requests to be correlated with
persisted execution records.

## Trace Storage

Completed traces are serialized into versioned JSONL records.

The storage location is configurable through an environment variable.

```dotenv
TRACE_STORE_PATH=data/traces/traces.jsonl
```

The default location is `data/traces/traces.jsonl` under the project root.

Storage features include:

- UTF-8 JSON serialization
- Schema versioning
- Thread-safe append operations within a single process
- Incremental trace reading
- Strict and fault-tolerant reading modes
- Best-effort persistence
- Worker-thread offloading for asynchronous middleware

Storage failures are logged without interrupting normal application
execution.

## Docker Persistence

A named Docker volume preserves traces across container recreation.

```bash
docker volume create copilot-traces
```

Include the following arguments when starting the container.

```bash
-v copilot-traces:/resources/traces \
-e TRACE_STORE_PATH=/resources/traces/traces.jsonl
```

## Operational Analytics

The analytics module aggregates persisted traces into HTTP, LLM
and tool execution metrics.

### HTTP metrics

- Total, successful and failed requests
- Success rate
- Mean latency
- P50, P95 and P99 latency

### LLM metrics

- Logical request count
- Individual attempt count
- Retry count
- Failed requests and attempts
- Reported token consumption
- Token reporting coverage

### Tool metrics

- Total executions
- Failed executions
- Success rate

Missing observations are represented separately from genuine zero
values where applicable.

## Running Experiments

Run the following commands from the project root.

### In-memory tracing

```bash
uv run python -m experiments.tracing_experiment
```

### Persistent trace storage

```bash
uv run python -m experiments.trace_store_experiment
```

### API tracing

Start the API and configure authentication credentials before
running the experiment. Ensure the experiment targets the correct port.

```bash
uv run python -m experiments.api_tracing_experiment
```

### Trace analytics

```bash
uv run python -m experiments.trace_analytics_experiment
```

The analytics experiment reads existing trace records without
making additional LLM requests.

## Metric Interpretation

HTTP success is determined using the recorded HTTP outcome.
A handled HTTP error can coexist with successful middleware execution.

LLM requests and individual retry attempts are counted separately.
Token usage is aggregated from logical LLM request spans to avoid
double counting.

Nested span durations can overlap and should not be summed
indiscriminately.

HTTP span durations exclude trace persistence and complete network
response transfer.

Latency distributions should be segmented by endpoint and outcome
when evaluating application performance.

## Privacy

HTTP tracing records selected operational metadata, including
HTTP method, route template and status code.

Request bodies, API keys, authorization headers and query parameters
are excluded from HTTP span attributes.

Generated trace files are excluded from version control.

## Validation

The implementation has been validated through:

- Unit and integration testing
- Concurrent request isolation testing
- Authentication failure diagnostics
- Local Docker container recreation
- Persistent volume verification
- AWS EC2 deployment
- Cloud execution trace aggregation

## Current Limitations

- JSONL storage uses process-local write synchronization.
- Multiple application workers require coordinated storage.
- Exact percentile calculations retain latency observations in memory.
- Trace retention and automatic rotation are not yet implemented.
- Persistence is best effort and adds latency to the current request.
- Operational metrics require representative traffic for meaningful
  performance analysis.

## Future Improvements

- Centralized trace storage
- OpenTelemetry integration
- Database-backed analytics
- Trace sampling and retention policies
- Endpoint-specific performance dashboards
- Automated reliability and latency alerts