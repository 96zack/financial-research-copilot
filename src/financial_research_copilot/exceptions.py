class CopilotError(Exception):
    """Base exception for Financial Research Copilot."""


class InvalidInputError(CopilotError):
    pass


class RetrievalError(CopilotError):
    pass


class LLMRequestError(CopilotError):
    pass


class ResponseValidationError(CopilotError):
    pass


class AgentExecutionLimitError(CopilotError):
    """Agent execution exceeded its configured limits."""

    pass
