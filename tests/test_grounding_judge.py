from unittest.mock import MagicMock, patch

import pytest

from financial_research_copilot.evaluation.grounding import (
    ClaimEvaluation,
    GroundingEvaluation,
)
from financial_research_copilot.evaluation.grounding_judge import (
    evaluate_grounding,
)
from financial_research_copilot.exceptions import ResponseValidationError


def test_evaluate_grounding():
    expected = GroundingEvaluation(
        claims=[
            ClaimEvaluation(
                claim="Product mix affected margins.",
                cited_sources=[1],
                supported=True,
                explanation="Source 1 supports the claim.",
            )
        ]
    )

    mock_response = MagicMock()
    mock_response.output_parsed = expected

    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
        patch(
            "financial_research_copilot.evaluation.grounding_judge.create_openai_client"
        ) as mock_create_client,
    ):
        mock_create_client.return_value.responses.parse.return_value.output_parsed = (
            expected
        )

        result = evaluate_grounding(
            answer="Product mix affected margins [Source 1].",
            context="[Source 1]\nProduct mix affected margins.",
        )

    assert result == expected

    mock_create_client.assert_called_once_with()

    mock_create_client.return_value.responses.parse.assert_called_once()


def test_evaluate_grounding_rejects_missing_output():
    with patch(
        "financial_research_copilot.evaluation.grounding_judge.create_openai_client"
    ) as mock_client:
        mock_parse = mock_client.return_value.responses.parse
        mock_parse.return_value.output_parsed = None

        with pytest.raises(
            ResponseValidationError,
            match="Judge did not return an evaluation",
        ):
            evaluate_grounding(
                answer="Apple reported revenue growth.",
                context="Apple reported revenue growth.",
            )

    mock_parse.assert_called_once()
