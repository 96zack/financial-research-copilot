import pytest

from financial_research_copilot.evaluation.agent_metrics import (
    excess_tool_calls,
    tool_selection_correct,
    tool_sequence_correct,
    tool_success_rate,
)
from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
)


@pytest.mark.parametrize(
    "actual, expected, correct",
    [
        (["search", "calc"], ["search", "calc"], True),
        (["calc", "search"], ["search", "calc"], True),
        (["search", "search", "calc"], ["search", "calc"], True),
        (["search"], ["search", "calc"], False),
        (["search", "calc", "metadata"], ["search", "calc"], False),
        ([], [], True),
        ([], ["search"], False),
        (["search"], [], False),
    ],
)
def test_tool_selection_correct(actual, expected, correct):
    assert tool_selection_correct(actual, expected) is correct


@pytest.mark.parametrize(
    "actual, expected, correct",
    [
        (["search", "calc"], ["search", "calc"], True),
        (["calc", "search"], ["search", "calc"], False),
        (["search", "metadata", "calc"], ["search", "calc"], True),
        (["search", "calc", "metadata"], ["search", "calc"], True),
        (["metadata", "search", "calc"], ["search", "calc"], True),
        (["search"], ["search", "calc"], False),
        (["search", "search"], ["search", "search"], True),
        (["search"], ["search", "search"], False),
        ([], [], True),
        ([], ["search"], False),
        (["search"], [], True),
    ],
)
def test_tool_sequence_correct(actual, expected, correct):
    assert tool_sequence_correct(actual, expected) is correct


@pytest.mark.parametrize(
    "success_flags, expected_rate",
    [
        ([], 1.0),
        ([True], 1.0),
        ([False], 0.0),
        ([True, True], 1.0),
        ([True, False], 0.5),
        ([True, True, False], 2 / 3),
        ([False, False], 0.0),
    ],
)
def test_tool_success_rate(success_flags, expected_rate):
    results = [
        ToolExecutionResult(
            call_id=f"call_{i}",
            name="search_filings",
            success=success,
        )
        for i, success in enumerate(success_flags)
    ]

    assert tool_success_rate(results) == pytest.approx(expected_rate)


@pytest.mark.parametrize(
    "actual, expected, excess",
    [
        (["search", "calc"], ["search", "calc"], 0),
        (["search", "search", "calc"], ["search", "calc"], 1),
        (["search"], ["search", "calc"], 0),
        (["search", "calc"], [], 2),
        ([], [], 0),
        ([], ["search"], 0),
        (["metadata", "calc"], ["search", "calc"], 0),
    ],
)
def test_excess_tool_calls(actual, expected, excess):
    assert excess_tool_calls(actual, expected) == excess
