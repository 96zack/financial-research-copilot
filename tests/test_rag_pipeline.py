from unittest.mock import patch

import pytest

from financial_research_copilot.exceptions import (
    InvalidInputError,
    ResponseValidationError,
    RetrievalError,
)
from financial_research_copilot.generation.rag_pipeline import (
    answer_question,
    answer_question_structured,
    answer_question_with_citations,
    format_context,
    validate_rag_inputs,
)
from financial_research_copilot.models.rag_response import (
    StructuredFinancialAnswer,
)
from tests.test_citations import make_chunk


def test_format_context():
    chunks = [
        "Apple relies on suppliers.",
        "Component shortages may increase costs.",
    ]

    result = format_context(chunks)

    assert result == (
        "[Source 1]\nApple relies on suppliers.\n\n"
        "[Source 2]\nComponent shortages may increase costs."
    )


def test_format_context_empty():
    assert format_context([]) == ""


def test_answer_question_empty_chunks():
    with pytest.raises(RetrievalError):
        answer_question("What are Apple's risks?", [])


def test_answer_question_calls_llm():
    chunks = [
        "Apple relies on suppliers.",
        "Component shortages may increase costs.",
    ]

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_answer",
        return_value="Supply shortages could increase costs.",
    ) as mock_generate:
        result = answer_question(
            "What are Apple's supply risks?",
            chunks,
        )

    assert result == "Supply shortages could increase costs."

    mock_generate.assert_called_once_with(
        "What are Apple's supply risks?",
        (
            "[Source 1]\nApple relies on suppliers.\n\n"
            "[Source 2]\nComponent shortages may increase costs."
        ),
    )


def test_answer_question_with_valid_citations():
    chunks = [
        make_chunk("chunk_001", "Apple relies on suppliers."),
        make_chunk("chunk_002", "Component costs affect margins."),
    ]

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_answer",
        return_value="Supplier risks [Source 1] and cost risks [Source 2].",
    ) as mock_generate:
        result = answer_question_with_citations(
            "What risks affect Apple's margins?",
            chunks,
        )

    assert result.citations_valid is True
    assert result.answer == "Supplier risks [Source 1] and cost risks [Source 2]."
    assert len(result.sources) == 2
    assert result.sources[0].chunk_id == "chunk_001"
    assert result.sources[1].chunk_id == "chunk_002"

    mock_generate.assert_called_once_with(
        "What risks affect Apple's margins?",
        (
            "[Source 1]\nApple relies on suppliers.\n\n"
            "[Source 2]\nComponent costs affect margins."
        ),
    )


def test_answer_question_with_invalid_citations():
    chunks = [
        make_chunk("chunk_001", "Apple relies on suppliers."),
    ]

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_answer",
        return_value="Apple faces supplier risks [Source 5].",
    ):
        result = answer_question_with_citations(
            "What are Apple's risks?",
            chunks,
        )

    assert result.citations_valid is False
    assert len(result.sources) == 1


def test_answer_question_structured_valid():
    chunks = [
        make_chunk("chunk_001", "Apple relies on suppliers."),
        make_chunk("chunk_002", "Component costs affect margins."),
    ]

    expected = StructuredFinancialAnswer(
        answer="Supplier risks [Source 1] and cost risks [Source 2].",
        cited_sources=[1, 2],
        insufficient_evidence=False,
    )

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_structured_answer",
        return_value=expected,
    ) as mock_generate:
        response = answer_question_structured(
            "What risks affect Apple's margins?",
            chunks,
        )

    assert response.result == expected
    assert response.citations_valid is True
    assert [source.chunk_id for source in response.sources] == [
        "chunk_001",
        "chunk_002",
    ]

    mock_generate.assert_called_once_with(
        "What risks affect Apple's margins?",
        (
            "[Source 1]\nApple relies on suppliers.\n\n"
            "[Source 2]\nComponent costs affect margins."
        ),
    )


def test_answer_question_structured_invalid_source():
    chunks = [make_chunk("chunk_001", "Apple relies on suppliers.")]

    expected = StructuredFinancialAnswer(
        answer="Apple faces supplier risks [Source 5].",
        cited_sources=[5],
        insufficient_evidence=False,
    )

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_structured_answer",
        return_value=expected,
    ):
        response = answer_question_structured(
            "What are Apple's risks?",
            chunks,
        )

    assert response.citations_valid is False


def test_answer_question_structured_citation_mismatch():
    chunks = [
        make_chunk("chunk_001", "Apple relies on suppliers."),
        make_chunk("chunk_002", "Component costs affect margins."),
    ]

    expected = StructuredFinancialAnswer(
        answer="Apple faces supplier risks [Source 2].",
        cited_sources=[1],
        insufficient_evidence=False,
    )

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_structured_answer",
        return_value=expected,
    ):
        response = answer_question_structured(
            "What are Apple's risks?",
            chunks,
        )

    assert response.citations_valid is False


def test_answer_question_structured_empty_chunks():
    with pytest.raises(RetrievalError):
        answer_question_structured("What are Apple's risks?", [])


@pytest.mark.parametrize(
    "question",
    ["", "   ", "\t", "\n", " \t\n "],
)
def test_validate_rag_inputs_rejects_empty_question(question):
    with pytest.raises(
        InvalidInputError,
        match="Question cannot be empty",
    ):
        validate_rag_inputs(question, ["Apple revenue"])


def test_validate_rag_inputs_rejects_empty_chunks():
    with pytest.raises(
        RetrievalError,
        match="Retrieved chunks cannot be empty",
    ):
        validate_rag_inputs("What is Apple's revenue?", [])


def test_validate_rag_inputs_accepts_valid_inputs():
    assert (
        validate_rag_inputs(
            "What is Apple's revenue?",
            ["Apple revenue"],
        )
        is None
    )


def test_validate_rag_inputs_prioritizes_question_validation():
    with pytest.raises(InvalidInputError):
        validate_rag_inputs("", [])


@pytest.mark.parametrize(
    "answer_function",
    [
        answer_question,
        answer_question_with_citations,
        answer_question_structured,
    ],
)
def test_rag_entry_points_reject_empty_chunks(answer_function):
    with pytest.raises(
        RetrievalError,
        match="Retrieved chunks cannot be empty",
    ):
        answer_function("What is Apple's revenue?", [])


@pytest.mark.parametrize(
    "answer_function, chunks",
    [
        pytest.param(
            answer_question,
            ["Apple revenue"],
            id="plain",
        ),
        pytest.param(
            answer_question_with_citations,
            [make_chunk("chunk-1", "Apple revenue")],
            id="citations",
        ),
        pytest.param(
            answer_question_structured,
            [make_chunk("chunk-1", "Apple revenue")],
            id="structured",
        ),
    ],
)
def test_rag_entry_points_reject_question_before_generation(answer_function, chunks):
    with (
        patch(
            "financial_research_copilot.generation.rag_pipeline.generate_answer"
        ) as mock_generate,
        patch(
            "financial_research_copilot.generation.rag_pipeline.generate_structured_answer"
        ) as mock_structured,
    ):
        with pytest.raises(InvalidInputError):
            answer_function("\t\n", chunks)

    mock_generate.assert_not_called()
    mock_structured.assert_not_called()


@pytest.mark.parametrize(
    "strict_citations, citations_valid, should_raise",
    [
        pytest.param(False, True, False, id="lenient-valid"),
        pytest.param(False, False, False, id="lenient-invalid"),
        pytest.param(True, True, False, id="strict-valid"),
        pytest.param(True, False, True, id="strict-invalid"),
    ],
)
def test_structured_answer_citation_policy(
    strict_citations,
    citations_valid,
    should_raise,
):
    chunks = [make_chunk("chunk-1", "Apple revenue grew.")]

    source_number = 1 if citations_valid else 99

    parsed_answer = StructuredFinancialAnswer(
        answer=f"Apple revenue grew. [Source {source_number}]",
        cited_sources=[source_number],
        insufficient_evidence=False,
    )

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_structured_answer",
        return_value=parsed_answer,
    ) as mock_generate:
        if should_raise:
            with pytest.raises(
                ResponseValidationError,
                match="Model returned invalid citations",
            ):
                answer_question_structured(
                    "What happened to Apple's revenue?",
                    chunks,
                    strict_citations=strict_citations,
                )
        else:
            response = answer_question_structured(
                "What happened to Apple's revenue?",
                chunks,
                strict_citations=strict_citations,
            )

            assert response.citations_valid is citations_valid
            assert response.result == parsed_answer

    mock_generate.assert_called_once()


def test_strict_citations_accepts_valid_abstention():
    chunks = [make_chunk("chunk-1", "Apple revenue grew.")]

    parsed_answer = StructuredFinancialAnswer(
        answer="The provided excerpts contain insufficient evidence.",
        cited_sources=[],
        insufficient_evidence=True,
    )

    with patch(
        "financial_research_copilot.generation.rag_pipeline.generate_structured_answer",
        return_value=parsed_answer,
    ):
        response = answer_question_structured(
            "What will Apple's revenue be in 2030?",
            chunks,
            strict_citations=True,
        )

    assert response.citations_valid is True
    assert response.result.insufficient_evidence is True
    assert response.result.cited_sources == []
