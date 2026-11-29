class CopilotError(Exception):
    """Base exception for Financial Research Copilot."""


# TODO:
# Define InvalidInputError inheriting from CopilotError.
class InvalidInputError(CopilotError):
    pass


# TODO:
# Define RetrievalError inheriting from CopilotError.
class RetrievalError(CopilotError):
    pass


# TODO:
# Define LLMRequestError inheriting from CopilotError.
class LLMRequestError(CopilotError):
    pass


# TODO:
# Define ResponseValidationError inheriting from CopilotError.
class ResponseValidationError(CopilotError):
    pass
