from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError, AuthenticationError, RateLimitError

from financial_research_copilot.generation.llm_client import (
    create_openai_client,
    generate_answer,
    generate_structured_answer,
)
from financial_research_copilot.models.rag_response import (
    StructuredFinancialAnswer,
)


def test_generate_structured_answer():
    expected = StructuredFinancialAnswer(
        answer="Apple's gross margin was affected by product mix [Source 1].",
        cited_sources=[1],
        insufficient_evidence=False,
    )

    mock_response = MagicMock()
    mock_response.output_parsed = expected

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
    ):
        mock_openai.return_value.responses.parse.return_value = mock_response

        result = generate_structured_answer(
            question="What affected Apple's gross margin?",
            context="[Source 1]\nProduct mix affected gross margin.",
        )

    assert result == expected
    mock_openai.return_value.responses.parse.assert_called_once()


def test_create_openai_client():
    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
    ):
        client = create_openai_client(timeout=15.0)

    mock_openai.assert_called_once_with(
        api_key="test-key",
        timeout=15.0,
        max_retries=0,
    )

    assert client is mock_openai.return_value


@pytest.mark.parametrize("timeout", [0, -1, -30])
def test_create_openai_client_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout should be positive"):
        create_openai_client(timeout=timeout)


def test_create_openai_client_missing_api_key():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="OPENAI_API_KEY is missing"):
            create_openai_client()


def test_generate_answer_recovers_from_connection_error():
    error = APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/responses",
        )
    )

    mock_response = MagicMock()
    mock_response.output_text = "Recovered successfully"

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
    ):
        mock_create = mock_openai.return_value.responses.create
        mock_create.side_effect = [error, mock_response]

        result = generate_answer(
            question="What is Apple's revenue?",
            context="Apple reported revenue growth.",
        )

    assert result == "Recovered successfully"
    assert mock_create.call_count == 2
    mock_sleep.assert_called_once()
    mock_openai.assert_called_once()


def test_generate_answer_does_not_retry_authentication_error():
    error = AuthenticationError(
        message="Invalid API key",
        response=httpx.Response(
            status_code=401,
            request=httpx.Request(
                "POST",
                "https://api.openai.com/v1/responses",
            ),
        ),
        body=None,
    )

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
    ):
        mock_create = mock_openai.return_value.responses.create
        mock_create.side_effect = error

        with pytest.raises(AuthenticationError) as exc_info:
            generate_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    assert exc_info.value is error
    mock_create.assert_called_once()
    mock_sleep.assert_not_called()
    mock_openai.assert_called_once()


def test_generate_answer_exhausts_retry_budget():
    error = APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/responses",
        )
    )

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
    ):
        mock_create = mock_openai.return_value.responses.create
        mock_create.side_effect = error

        with pytest.raises(APIConnectionError) as exc_info:
            generate_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    assert exc_info.value is error
    assert mock_create.call_count == 3
    assert mock_sleep.call_count == 2
    mock_openai.assert_called_once()


def make_rate_limit_error(code: str) -> RateLimitError:
    return RateLimitError(
        message="Rate limit exceeded",
        response=httpx.Response(
            status_code=429,
            request=httpx.Request(
                "POST",
                "https://api.openai.com/v1/responses",
            ),
        ),
        body={"code": code},
    )


def test_structured_answer_does_not_retry_insufficient_quota():
    error = make_rate_limit_error("insufficient_quota")

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
    ):
        mock_parse = mock_openai.return_value.responses.parse
        mock_parse.side_effect = error

        with pytest.raises(RateLimitError) as exc_info:
            generate_structured_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    assert exc_info.value is error
    mock_parse.assert_called_once()
    mock_sleep.assert_not_called()


def test_structured_answer_recovers_from_rate_limit():
    error = make_rate_limit_error("rate_limit_exceeded")

    expected = StructuredFinancialAnswer(
        answer="Apple reported revenue growth [Source 1].",
        cited_sources=[1],
        insufficient_evidence=False,
    )

    mock_response = MagicMock()
    mock_response.output_parsed = expected

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch("financial_research_copilot.generation.llm_client.OpenAI") as mock_openai,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
    ):
        mock_parse = mock_openai.return_value.responses.parse
        mock_parse.side_effect = [error, mock_response]

        result = generate_structured_answer(
            question="What happened to Apple's revenue?",
            context="Apple reported revenue growth.",
        )

    assert result == expected
    assert mock_parse.call_count == 2
    mock_sleep.assert_called_once()
    mock_openai.assert_called_once()
