import json
import logging
from dataclasses import asdict
from unittest.mock import Mock, patch

import pytest

from experiments.rag_eval_dataset import RAGEvalCase
from experiments.rag_eval_runner import (
    RAGEvalResult,
    evaluate_case,
    evaluate_cases,
    summarize_results,
)
from financial_research_copilot.evaluation.grounding import (
    ClaimEvaluation,
    GroundingEvaluation,
)
from financial_research_copilot.exceptions import (
    LLMRequestError,
    ResponseValidationError,
    RetrievalError,
)
from financial_research_copilot.generation.citations import CitationSource
from financial_research_copilot.generation.rag_pipeline import (
    StructuredRAGResponse,
)
from financial_research_copilot.models.rag_response import (
    StructuredFinancialAnswer,
)
from tests.factories import make_chunk


def make_result(
    coverage: float = 1.0,
    precision: float = 1.0,
    grounding: float = 1.0,
    abstention: bool = True,
    validity: bool = True,
) -> RAGEvalResult:
    return RAGEvalResult(
        case_id="test_case",
        question="Test question",
        answer="Test answer",
        citation_coverage=coverage,
        citation_precision=precision,
        grounding_score=grounding,
        citations_valid=validity,
        insufficient_evidence=False,
        abstention_correct=abstention,
    )


def test_summarize_results_perfect():
    results = [make_result(), make_result()]

    summary = summarize_results(results)

    assert summary == {
        "citation_coverage": 1.0,
        "citation_precision": 1.0,
        "grounding_score": 1.0,
        "abstention_accuracy": 1.0,
        "citation_validity_rate": 1.0,
    }


def test_summarize_results_mixed():
    results = [
        make_result(1.0, 1.0, 1.0, True, True),
        make_result(0.5, 0.5, 0.8, False, False),
        make_result(0.0, 1.0, 0.6, True, False),
    ]

    summary = summarize_results(results)

    assert summary["citation_coverage"] == pytest.approx(0.5)
    assert summary["citation_precision"] == pytest.approx(2.5 / 3)
    assert summary["grounding_score"] == pytest.approx(0.8)
    assert summary["abstention_accuracy"] == pytest.approx(2 / 3)
    assert summary["citation_validity_rate"] == pytest.approx(1 / 3)


def test_summarize_results_empty():
    with pytest.raises(ValueError, match="results cannot be empty"):
        summarize_results([])


def test_evaluate_case():
    case = RAGEvalCase(
        case_id="gross_margin",
        question="What affected Apple's gross margin?",
        expected_source_topics=("product mix",),
        should_abstain=False,
    )

    source_text = "Product mix contributed to higher gross margin."
    chunks = [make_chunk("chunk-1", source_text)]

    mock_rag_response = StructuredRAGResponse(
        result=StructuredFinancialAnswer(
            answer="Product mix affected margins [Source 1].",
            cited_sources=[1],
            insufficient_evidence=False,
        ),
        sources=[
            CitationSource(
                source_number=1,
                chunk_id="chunk-1",
                text=source_text,
            )
        ],
        citations_valid=True,
    )

    mock_grounding = GroundingEvaluation(
        claims=[
            ClaimEvaluation(
                claim="Product mix affected margins.",
                cited_sources=[1],
                supported=True,
                explanation="Source 1 supports the claim.",
            )
        ]
    )

    with (
        patch(
            "experiments.rag_eval_runner.answer_question_structured",
            return_value=mock_rag_response,
        ) as mock_generate,
        patch(
            "experiments.rag_eval_runner.evaluate_grounding",
            return_value=mock_grounding,
        ) as mock_judge,
    ):
        result = evaluate_case(case, chunks)

    assert result.case_id == case.case_id
    assert result.question == case.question
    assert result.answer == mock_rag_response.result.answer

    assert result.citation_coverage == 1.0
    assert result.citation_precision == 1.0
    assert result.grounding_score == 1.0

    assert result.citations_valid is True
    assert result.insufficient_evidence is False
    assert result.abstention_correct is True

    mock_generate.assert_called_once_with(
        question=case.question,
        retrieved_chunks=chunks,
    )

    mock_judge.assert_called_once_with(
        answer=mock_rag_response.result.answer,
        context=f"[Source 1]\n{source_text}",
    )


@pytest.fixture
def eval_cases() -> list[RAGEvalCase]:
    return [
        RAGEvalCase(
            case_id=f"case-{i}",
            question=f"Question {i}",
            expected_source_topics=("revenue",),
            should_abstain=False,
        )
        for i in range(1, 4)
    ]


@pytest.fixture
def eval_results(eval_cases) -> list[RAGEvalResult]:
    return [
        RAGEvalResult(
            case_id=case.case_id,
            question=case.question,
            answer="Apple revenue grew. [Source 1]",
            citation_coverage=1.0,
            citation_precision=1.0,
            grounding_score=1.0,
            citations_valid=True,
            insufficient_evidence=False,
            abstention_correct=True,
        )
        for case in eval_cases
    ]


def test_evaluate_cases_all_succeed(eval_cases, eval_results):
    evaluate = Mock(side_effect=eval_results)

    run = evaluate_cases(
        cases=eval_cases,
        evaluate=evaluate,
    )

    assert run.results == eval_results
    assert run.failures == []
    assert run.total_cases == 3
    assert run.success_rate == 1.0
    assert evaluate.call_count == 3


def test_evaluate_cases_partial_success(
    eval_cases,
    eval_results,
    caplog,
):
    evaluate = Mock(
        side_effect=[
            eval_results[0],
            LLMRequestError("Connection failed"),
            eval_results[2],
        ]
    )

    with caplog.at_level(logging.WARNING):
        run = evaluate_cases(
            cases=eval_cases,
            evaluate=evaluate,
        )

    assert run.results == [
        eval_results[0],
        eval_results[2],
    ]

    assert len(run.failures) == 1

    failure = run.failures[0]

    assert failure.case_id == "case-2"
    assert failure.question == "Question 2"
    assert failure.error_type == "LLMRequestError"
    assert failure.error_message == "Connection failed"

    assert run.total_cases == 3
    assert run.success_rate == pytest.approx(2 / 3)
    assert evaluate.call_count == 3

    assert any(
        "case_id=case-2" in message and "error_type=LLMRequestError" in message
        for message in caplog.messages
    )


def test_evaluate_cases_all_fail(eval_cases):
    evaluate = Mock(
        side_effect=[
            LLMRequestError("Connection failed"),
            RetrievalError("No retrieved chunks"),
            ResponseValidationError("Invalid citations"),
        ]
    )

    run = evaluate_cases(
        cases=eval_cases,
        evaluate=evaluate,
    )

    assert run.results == []
    assert len(run.failures) == 3
    assert run.total_cases == 3
    assert run.success_rate == 0.0

    assert [failure.error_type for failure in run.failures] == [
        "LLMRequestError",
        "RetrievalError",
        "ResponseValidationError",
    ]

    assert evaluate.call_count == 3


def test_evaluate_cases_empty_dataset():
    evaluate = Mock()

    run = evaluate_cases(
        cases=[],
        evaluate=evaluate,
    )

    assert run.results == []
    assert run.failures == []
    assert run.total_cases == 0
    assert run.success_rate == 0.0

    evaluate.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        TypeError("Unexpected type"),
        AttributeError("Missing attribute"),
        ValueError("Unexpected value"),
    ],
)
def test_evaluate_cases_propagates_unexpected_errors(
    eval_cases,
    eval_results,
    error,
):
    evaluate = Mock(
        side_effect=[
            eval_results[0],
            error,
            eval_results[2],
        ]
    )

    with pytest.raises(type(error)) as exc_info:
        evaluate_cases(
            cases=eval_cases,
            evaluate=evaluate,
        )

    assert exc_info.value is error
    assert evaluate.call_count == 2


def test_evaluation_failure_is_json_serializable(eval_cases):
    evaluate = Mock(side_effect=LLMRequestError("Connection failed"))

    run = evaluate_cases(
        cases=eval_cases[:1],
        evaluate=evaluate,
    )

    serialized = json.dumps(asdict(run))
    restored = json.loads(serialized)

    assert restored["results"] == []
    assert restored["failures"][0] == {
        "case_id": "case-1",
        "question": "Question 1",
        "error_type": "LLMRequestError",
        "error_message": "Connection failed",
    }
