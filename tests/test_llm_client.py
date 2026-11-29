import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError, AuthenticationError, RateLimitError

from financial_research_copilot.exceptions import (
    LLMRequestError,
    ResponseValidationError,
)
from financial_research_copilot.generation.llm_client import (
    create_openai_client,
    execute_llm_request,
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

        with pytest.raises(LLMRequestError) as exc_info:
            generate_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    assert exc_info.value.__cause__ is error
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

        with pytest.raises(LLMRequestError) as exc_info:
            generate_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    assert exc_info.value.__cause__ is error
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

        with pytest.raises(LLMRequestError) as exc_info:
            generate_structured_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    assert exc_info.value.__cause__ is error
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


def test_execute_llm_request_logs_latency(caplog):
    operation = MagicMock(return_value="success")

    with (
        patch(
            "financial_research_copilot.generation.llm_client.time.perf_counter",
            side_effect=[100.0, 101.25],
        ),
        caplog.at_level(logging.INFO),
    ):
        result = execute_llm_request(operation=operation)

    assert result == "success"
    operation.assert_called_once()

    assert any(
        "latency_ms=1250.00" in message and "success=True" in message
        for message in caplog.messages
    )


def test_execute_llm_request_logs_latency_on_failure(caplog):
    operation = MagicMock(side_effect=ValueError("Invalid request"))

    with (
        patch(
            "financial_research_copilot.generation.llm_client.time.perf_counter",
            side_effect=[100.0, 100.5],
        ),
        caplog.at_level(logging.INFO),
    ):
        with pytest.raises(ValueError, match="Invalid request"):
            execute_llm_request(operation=operation)

    operation.assert_called_once()
    assert any(
        "latency_ms=500.00" in message and "success=False" in message
        for message in caplog.messages
    )


def test_execute_llm_request_complete_telemetry(caplog, monkeypatch):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", "2.0")
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", "8.0")

    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=2400,
            output_tokens=400,
            total_tokens=2800,
        )
    )

    operation = MagicMock(return_value=response)

    with caplog.at_level(logging.INFO):
        result = execute_llm_request(
            operation=operation,
            model="example-model",
            operation_name="structured_generation",
        )

    assert result is response
    operation.assert_called_once()

    assert any(
        "model=example-model" in message
        and "operation=structured_generation" in message
        and "success=True" in message
        and "input_tokens=2400" in message
        and "output_tokens=400" in message
        and "total_tokens=2800" in message
        and "estimated_cost_usd=0.008000" in message
        for message in caplog.messages
    )


def test_execute_llm_request_invalid_pricing(caplog, monkeypatch):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", "invalid")
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", "8.0")

    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
    )

    operation = MagicMock(return_value=response)

    with caplog.at_level(logging.INFO):
        result = execute_llm_request(
            operation=operation,
            model="example-model",
        )

    assert result is response

    assert "Invalid model pricing configuration" in caplog.messages

    assert any(
        "success=True" in message
        and "input_tokens=100" in message
        and "estimated_cost_usd=unknown" in message
        for message in caplog.messages
    )


def test_execute_llm_request_telemetry_failure(caplog):
    operation = MagicMock(return_value="success")

    with (
        patch(
            "financial_research_copilot.generation.llm_client."
            "build_llm_request_metrics",
            side_effect=RuntimeError("Telemetry failure"),
        ),
        caplog.at_level(logging.WARNING),
    ):
        result = execute_llm_request(operation=operation)

    assert result == "success"
    operation.assert_called_once()

    assert "Failed to record LLM telemetry (RuntimeError)" in caplog.messages


def test_execute_llm_request_preserves_original_error(caplog):
    original_error = ValueError("Invalid request")
    operation = MagicMock(side_effect=original_error)

    with (
        patch(
            "financial_research_copilot.generation.llm_client."
            "build_llm_request_metrics",
            side_effect=RuntimeError("Telemetry failure"),
        ),
        caplog.at_level(logging.WARNING),
    ):
        with pytest.raises(ValueError) as exc_info:
            execute_llm_request(operation=operation)

    assert exc_info.value is original_error
    operation.assert_called_once()

    assert "Failed to record LLM telemetry (RuntimeError)" in caplog.messages


def test_execute_llm_request_translates_connection_error():
    original_error = APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1/responses")
    )

    operation = MagicMock(side_effect=original_error)

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(
            LLMRequestError,
            match=r"LLM request failed \(APIConnectionError\)",
        ) as exc_info:
            execute_llm_request(operation=operation)

    assert operation.call_count == 3
    assert mock_sleep.call_count == 2
    assert exc_info.value.__cause__ is original_error


def test_execute_llm_request_translates_authentication_error():
    original_error = AuthenticationError(
        message="Invalid credentials",
        response=httpx.Response(
            status_code=401,
            request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
        ),
        body=None,
    )

    operation = MagicMock(side_effect=original_error)

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(
            LLMRequestError,
            match="AuthenticationError",
        ) as exc_info:
            execute_llm_request(operation=operation)

    operation.assert_called_once()
    mock_sleep.assert_not_called()

    assert exc_info.value.__cause__ is original_error
    assert "Invalid credentials" not in str(exc_info.value)


def test_execute_llm_request_preserves_programming_error():
    original_error = TypeError("Unexpected argument")
    operation = MagicMock(side_effect=original_error)

    with pytest.raises(TypeError) as exc_info:
        execute_llm_request(operation=operation)

    assert exc_info.value is original_error
    operation.assert_called_once()


def test_execute_llm_request_logs_translated_failure(caplog):
    original_error = APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1/responses")
    )

    operation = MagicMock(side_effect=original_error)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(LLMRequestError):
            execute_llm_request(
                operation=operation,
                max_attempts=1,
                model="example-model",
                operation_name="structured_generation",
            )

    assert any(
        "model=example-model" in message
        and "operation=structured_generation" in message
        and "success=False" in message
        and "estimated_cost_usd=unknown" in message
        for message in caplog.messages
    )


@pytest.mark.parametrize("answer", ["", "   ", "\t\n"])
def test_generate_answer_rejects_empty_output(answer):
    with patch(
        "financial_research_copilot.generation.llm_client.create_openai_client"
    ) as mock_client:
        mock_create = mock_client.return_value.responses.create
        mock_create.return_value.output_text = answer

        with pytest.raises(
            ResponseValidationError,
            match="Model returned an empty answer",
        ):
            generate_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    mock_create.assert_called_once()


def test_generate_structured_answer_rejects_missing_output():
    with patch(
        "financial_research_copilot.generation.llm_client.create_openai_client"
    ) as mock_client:
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.return_value.output_parsed = None

        with pytest.raises(
            ResponseValidationError,
            match="Model did not return a structured answer",
        ):
            generate_structured_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    mock_parse.assert_called_once()


@pytest.mark.parametrize("answer", ["", "   ", "\t\n"])
def test_generate_structured_answer_rejects_empty_answer(answer):
    parsed_answer = StructuredFinancialAnswer(
        answer=answer,
        cited_sources=[],
        insufficient_evidence=False,
    )

    with patch(
        "financial_research_copilot.generation.llm_client.create_openai_client"
    ) as mock_client:
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.return_value.output_parsed = parsed_answer

        with pytest.raises(
            ResponseValidationError,
            match="Model returned an empty answer",
        ):
            generate_structured_answer(
                question="What is Apple's revenue?",
                context="Apple reported revenue growth.",
            )

    mock_parse.assert_called_once()
