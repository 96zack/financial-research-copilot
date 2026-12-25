from fastapi import Depends, FastAPI, Response

from financial_research_copilot.api.auth import require_api_key
from financial_research_copilot.api.concurrency import (
    acquire_request_slot,
)
from financial_research_copilot.api.error_handlers import (
    handle_copilot_error,
)
from financial_research_copilot.api.schemas import (
    AgentRequest,
    AgentResponse,
    HealthResponse,
    RAGRequest,
    RAGResponse,
    ReadinessResponse,
)
from financial_research_copilot.api.tracing_middleware import (
    tracing_middleware,
)
from financial_research_copilot.exceptions import CopilotError
from financial_research_copilot.services.agent_service import (
    run_agent_service,
)
from financial_research_copilot.services.rag_service import (
    run_rag_service,
)
from financial_research_copilot.services.readiness_service import (
    check_auth_configuration,
    check_llm_configuration,
    check_vector_store,
)

app = FastAPI(
    title="Financial Research Copilot",
    version="0.1.0",
)
app.middleware("http")(tracing_middleware)
app.add_exception_handler(
    CopilotError,
    handle_copilot_error,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Check whether the application is running."""
    return HealthResponse()


@app.get("/ready", response_model=ReadinessResponse)
def ready(response: Response) -> ReadinessResponse:
    vector_store = check_vector_store()
    llm_configured = check_llm_configuration()
    auth_configured = check_auth_configuration()

    is_ready = vector_store and llm_configured and auth_configured

    response.status_code = 200 if is_ready else 503

    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        vector_store=vector_store,
        llm_configured=llm_configured,
        auth_configured=auth_configured,
    )


@app.post(
    "/v1/rag", response_model=RAGResponse, dependencies=[Depends(require_api_key)]
)
def rag_endpoint(request: RAGRequest) -> RAGResponse:
    """Answer a financial question using retrieved SEC filings."""
    with acquire_request_slot():
        return run_rag_service(
            question=request.question,
            k=request.k,
        )


@app.post(
    "/v1/agent", response_model=AgentResponse, dependencies=[Depends(require_api_key)]
)
def agent_endpoint(request: AgentRequest) -> AgentResponse:
    """Execute the financial research agent."""
    with acquire_request_slot():
        return run_agent_service(
            question=request.question,
            max_iterations=request.max_iterations,
            max_tool_calls=request.max_tool_calls,
        )
