import logging
from unittest.mock import patch

import pytest

from financial_research_copilot.exceptions import (
    InvalidInputError,
    LLMRequestError,
    ResponseValidationError,
)
from financial_research_copilot.generation.rag_pipeline import (
    answer_question_structured,
)
from financial_research_copilot.models.rag_response import (
    StructuredFinancialAnswer,
)
from tests.factories import (
    make_authentication_error,
    make_chunk,
    make_connection_error,
    make_rate_limit_error,
    make_structured_llm_response,
)


def test_structured_llm_response_factory():
    response = make_structured_llm_response(
        answer="Apple revenue grew. [Source 1]",
        cited_sources=[1],
        input_tokens=800,
        output_tokens=100,
    )

    assert isinstance(
        response.output_parsed,
        StructuredFinancialAnswer,
    )
    assert response.output_parsed.answer == ("Apple revenue grew. [Source 1]")
    assert response.output_parsed.cited_sources == [1]
    assert response.output_parsed.insufficient_evidence is False

    assert response.usage.input_tokens == 800
    assert response.usage.output_tokens == 100
    assert response.usage.total_tokens == 900


def test_structured_rag_integration_success():
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew by 10%."),
        make_chunk("chunk-2", "Services revenue increased."),
    ]

    mock_response = make_structured_llm_response(
        answer="Apple revenue grew by 10%. [Source 1]",
        cited_sources=[1],
    )

    with patch(
        "financial_research_copilot.generation.llm_client.create_openai_client"
    ) as mock_client:
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.return_value = mock_response

        response = answer_question_structured(
            question="How much did Apple revenue grow?",
            retrieved_chunks=chunks,
            strict_citations=True,
        )

    assert response.result.answer == ("Apple revenue grew by 10%. [Source 1]")
    assert response.citations_valid is True
    assert response.result.insufficient_evidence is False
    assert len(response.sources) == 2
    assert response.sources[0].chunk_id == "chunk-1"

    mock_parse.assert_called_once()

    request_kwargs = mock_parse.call_args.kwargs

    assert "[Source 1]" in request_kwargs["input"]
    assert "Apple revenue grew by 10%." in request_kwargs["input"]
    assert "[Source 2]" in request_kwargs["input"]
    assert "Services revenue increased." in request_kwargs["input"]
    assert "How much did Apple revenue grow?" in request_kwargs["input"]
    assert request_kwargs["text_format"] is StructuredFinancialAnswer


def test_structured_rag_integration_telemetry(caplog):
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew."),
    ]

    mock_response = make_structured_llm_response(
        answer="Apple revenue grew. [Source 1]",
        cited_sources=[1],
        input_tokens=2400,
        output_tokens=400,
    )

    with (
        patch.dict(
            "os.environ",
            {
                "OPENAI_MODEL": "integration-test-model",
                "OPENAI_INPUT_COST_PER_MILLION": "2",
                "OPENAI_OUTPUT_COST_PER_MILLION": "8",
            },
        ),
        patch(
            "financial_research_copilot.generation.llm_client.create_openai_client"
        ) as mock_client,
        caplog.at_level(logging.INFO),
    ):
        mock_client.return_value.responses.parse.return_value = mock_response

        response = answer_question_structured(
            question="What happened to Apple revenue?",
            retrieved_chunks=chunks,
            strict_citations=True,
        )

    assert response.citations_valid is True

    assert any(
        "model=integration-test-model" in message
        and "operation=text_generation_structured" in message
        and "success=True" in message
        and "input_tokens=2400" in message
        and "output_tokens=400" in message
        and "total_tokens=2800" in message
        and "estimated_cost_usd=0.008000" in message
        for message in caplog.messages
    )


def test_structured_rag_integration_abstention():
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew."),
    ]

    mock_response = make_structured_llm_response(
        answer="The provided excerpts contain insufficient evidence.",
        cited_sources=[],
        insufficient_evidence=True,
    )

    with patch(
        "financial_research_copilot.generation.llm_client.create_openai_client"
    ) as mock_client:
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.return_value = mock_response

        response = answer_question_structured(
            question="What will Apple's revenue be in 2030?",
            retrieved_chunks=chunks,
            strict_citations=True,
        )

    assert response.result.insufficient_evidence is True
    assert response.result.cited_sources == []
    assert response.citations_valid is True

    mock_parse.assert_called_once()


@pytest.mark.parametrize(
    "error_factory",
    [
        pytest.param(make_connection_error, id="connection-error"),
        pytest.param(make_rate_limit_error, id="rate-limit-error"),
    ],
)
def test_rag_integration_recovers_from_transient_failure(
    error_factory,
    caplog,
):
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew."),
    ]

    mock_response = make_structured_llm_response(
        answer="Apple revenue grew. [Source 1]",
        cited_sources=[1],
    )

    with (
        patch(
            "financial_research_copilot.generation.llm_client.create_openai_client"
        ) as mock_client,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
        caplog.at_level(logging.INFO),
    ):
        mock_parse = mock_client.return_value.responses.parse

        mock_parse.side_effect = [
            error_factory(),
            mock_response,
        ]

        response = answer_question_structured(
            question="What happened to Apple revenue?",
            retrieved_chunks=chunks,
            strict_citations=True,
        )

    assert response.citations_valid is True
    assert mock_parse.call_count == 2
    mock_sleep.assert_called_once()

    assert mock_parse.call_args_list[0] == mock_parse.call_args_list[1]

    assert any(
        "success=True" in message and "operation=text_generation_structured" in message
        for message in caplog.messages
    )


@pytest.mark.parametrize(
    "error_factory, expected_attempts",
    [
        pytest.param(
            make_connection_error,
            3,
            id="persistent-connection-error",
        ),
        pytest.param(
            make_rate_limit_error,
            3,
            id="persistent-rate-limit",
        ),
        pytest.param(
            make_authentication_error,
            1,
            id="authentication-error",
        ),
        pytest.param(
            lambda: make_rate_limit_error("insufficient_quota"),
            1,
            id="insufficient-quota",
        ),
    ],
)
def test_rag_integration_propagates_llm_failure(
    error_factory,
    expected_attempts,
    caplog,
):
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew."),
    ]

    original_error = error_factory()

    with (
        patch(
            "financial_research_copilot.generation.llm_client.create_openai_client"
        ) as mock_client,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
        caplog.at_level(logging.WARNING),
    ):
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.side_effect = original_error

        with pytest.raises(LLMRequestError) as exc_info:
            answer_question_structured(
                question="What happened to Apple revenue?",
                retrieved_chunks=chunks,
            )

    assert exc_info.value.__cause__ is original_error
    assert mock_parse.call_count == expected_attempts
    assert mock_sleep.call_count == expected_attempts - 1

    assert any(
        "success=False" in message and "operation=text_generation_structured" in message
        for message in caplog.messages
    )


@pytest.mark.parametrize(
    "answer, cited_sources, expected_message",
    [
        pytest.param(
            "",
            [],
            "Model returned an empty answer",
            id="empty-answer",
        ),
        pytest.param(
            "Apple revenue grew. [Source 99]",
            [99],
            "Model returned invalid citations",
            id="nonexistent-source",
        ),
        pytest.param(
            "Apple revenue grew. [Source 1]",
            [],
            "Model returned invalid citations",
            id="citation-mismatch",
        ),
    ],
)
def test_rag_integration_rejects_invalid_response(
    answer,
    cited_sources,
    expected_message,
):
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew."),
    ]

    mock_response = make_structured_llm_response(
        answer=answer,
        cited_sources=cited_sources,
    )

    with (
        patch(
            "financial_research_copilot.generation.llm_client.create_openai_client"
        ) as mock_client,
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
    ):
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.return_value = mock_response

        with pytest.raises(
            ResponseValidationError,
            match=expected_message,
        ):
            answer_question_structured(
                question="What happened to Apple revenue?",
                retrieved_chunks=chunks,
                strict_citations=True,
            )

    mock_parse.assert_called_once()
    mock_sleep.assert_not_called()


def test_rag_integration_rejects_input_before_client_creation():
    chunks = [
        make_chunk("chunk-1", "Apple revenue grew."),
    ]

    with patch(
        "financial_research_copilot.generation.llm_client.create_openai_client"
    ) as mock_client:
        with pytest.raises(InvalidInputError):
            answer_question_structured(
                question="   ",
                retrieved_chunks=chunks,
            )

    mock_client.assert_not_called()
