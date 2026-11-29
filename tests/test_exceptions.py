import pytest

from financial_research_copilot.exceptions import (
    CopilotError,
    InvalidInputError,
    LLMRequestError,
    ResponseValidationError,
    RetrievalError,
)

EXCEPTION_TYPES = [
    InvalidInputError,
    RetrievalError,
    LLMRequestError,
    ResponseValidationError,
]


def test_copilot_error_inherits_from_exception():
    assert issubclass(CopilotError, Exception)


@pytest.mark.parametrize("error_type", EXCEPTION_TYPES)
def test_exception_inheritance(error_type):
    assert issubclass(error_type, CopilotError)


@pytest.mark.parametrize("error_type", EXCEPTION_TYPES)
def test_exception_message(error_type):
    error = error_type("Example failure")

    assert str(error) == "Example failure"


@pytest.mark.parametrize("error_type", EXCEPTION_TYPES)
def test_exception_can_be_caught_by_base_class(error_type):
    with pytest.raises(CopilotError) as exc_info:
        raise error_type("Example failure")

    assert type(exc_info.value) is error_type
