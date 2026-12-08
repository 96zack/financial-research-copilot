from fastapi import FastAPI

from financial_research_copilot.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
)

app = FastAPI(
    title="Financial Research Copilot",
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Check whether the application is running."""
    return HealthResponse()


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    return AskResponse(
        answer=f"Mock answer for: {request.question}",
        sources=[],
    )
