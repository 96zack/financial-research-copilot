from fastapi import FastAPI

from financial_research_copilot.api.error_handlers import (
    handle_copilot_error,
)
from financial_research_copilot.api.schemas import (
    AgentRequest,
    AgentResponse,
    HealthResponse,
    RAGRequest,
    RAGResponse,
)
from financial_research_copilot.exceptions import CopilotError
from financial_research_copilot.services.agent_service import (
    run_agent_service,
)
from financial_research_copilot.services.rag_service import (
    run_rag_service,
)

app = FastAPI(
    title="Financial Research Copilot",
    version="0.1.0",
)
app.add_exception_handler(
    CopilotError,
    handle_copilot_error,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Check whether the application is running."""
    return HealthResponse()


@app.post("/v1/rag", response_model=RAGResponse)
def rag_endpoint(request: RAGRequest) -> RAGResponse:
    """Answer a financial question using retrieved SEC filings."""
    return run_rag_service(
        question=request.question,
        k=request.k,
    )


@app.post("/v1/agent", response_model=AgentResponse)
def agent_endpoint(request: AgentRequest) -> AgentResponse:
    """Execute the financial research agent."""
    return run_agent_service(
        question=request.question,
        max_iterations=request.max_iterations,
        max_tool_calls=request.max_tool_calls,
    )
