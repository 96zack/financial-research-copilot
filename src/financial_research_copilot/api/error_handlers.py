import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from financial_research_copilot.api.schemas import ErrorResponse
from financial_research_copilot.exceptions import (
    AgentExecutionLimitError,
    CopilotError,
    InvalidInputError,
    LLMRequestError,
    ResponseValidationError,
    RetrievalError,
)

logger = logging.getLogger(__name__)

ERROR_MAPPING: dict[type[CopilotError], tuple[int, str, str]] = {
    InvalidInputError: (
        400,
        "invalid_input",
        "The request contains invalid input.",
    ),
    RetrievalError: (
        503,
        "retrieval_unavailable",
        "Document retrieval is unavailable.",
    ),
    LLMRequestError: (
        502,
        "llm_request_failed",
        "The language model request failed.",
    ),
    ResponseValidationError: (
        502,
        "invalid_llm_response",
        "The language model returned an invalid response.",
    ),
    AgentExecutionLimitError: (
        422,
        "agent_execution_limit",
        "The agent exceeded its execution limits.",
    ),
}

DEFAULT_ERROR = (
    500,
    "internal_error",
    "An internal error occurred.",
)


async def handle_copilot_error(
    request: Request,
    exc: CopilotError,
) -> JSONResponse:
    status_code, error_code, message = ERROR_MAPPING.get(
        type(exc),
        DEFAULT_ERROR,
    )

    if status_code >= 500:
        logger.error(
            "Request failed | path=%s error=%s status=%s",
            request.url.path,
            type(exc).__name__,
            status_code,
        )
    else:
        logger.warning(
            "Request failed | path=%s error=%s status=%s",
            request.url.path,
            type(exc).__name__,
            status_code,
        )

    error_response = ErrorResponse(error_code=error_code, message=message)

    return JSONResponse(
        status_code=status_code,
        content=error_response.model_dump(mode="json"),
    )
