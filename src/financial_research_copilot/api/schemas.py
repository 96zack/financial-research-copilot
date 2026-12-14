from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class ErrorResponse(BaseModel):
    error_code: str
    message: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


class ResearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=2000)


class RAGRequest(ResearchRequest):
    k: int = Field(default=3, ge=1, le=10)


class AgentRequest(ResearchRequest):
    max_iterations: int = Field(default=5, ge=0, le=10)
    max_tool_calls: int = Field(default=10, ge=0, le=20)


class SourceResponse(BaseModel):
    source_number: int
    chunk_id: str
    text: str


class RAGResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    cited_sources: list[int]
    citations_valid: bool
    insufficient_evidence: bool


class ToolResultResponse(BaseModel):
    name: str
    success: bool
    output: Any = None
    error_type: str | None = None
    error_message: str | None = None


class AgentResponse(BaseModel):
    answer: str
    iterations: int
    tool_calls: int
    tool_results: list[ToolResultResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"] = Field(default="ok")


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    vector_store: bool
    llm_configured: bool
    auth_configured: bool
