from unittest.mock import Mock

import pytest

from experiments import agent_eval_runner
from experiments.agent_eval_dataset import AgentEvalCase
from financial_research_copilot.agents.financial_agent import (
    AgentResponse,
)
from financial_research_copilot.exceptions import LLMRequestError
from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
)

SEARCH = "search_filings"
CALC = "calculate_percentage_change"
METADATA = "get_latest_filing"


@pytest.fixture
def mock_agent(monkeypatch):
    mock = Mock()

    monkeypatch.setattr(
        agent_eval_runner,
        "run_agent",
        mock,
    )

    return mock


def make_response(tools, success_flags=None, iterations=1):
    if success_flags is None:
        success_flags = [True] * len(tools)

    return AgentResponse(
        answer="Test answer",
        response_id="response_1",
        iterations=iterations,
        tool_results=[
            ToolExecutionResult(
                call_id=f"call_{i}",
                name=name,
                success=success,
            )
            for i, (name, success) in enumerate(zip(tools, success_flags, strict=True))
        ],
    )


@pytest.mark.parametrize(
    "actual, expected, require_order, passed",
    [
        ([], (), False, True),
        ([CALC], (CALC,), False, True),
        ([SEARCH], (SEARCH, CALC), False, False),
        ([SEARCH, CALC], (SEARCH,), False, False),
        ([SEARCH, CALC], (SEARCH, CALC), True, True),
        ([CALC, SEARCH], (SEARCH, CALC), True, False),
        ([SEARCH, METADATA], (METADATA, SEARCH), False, True),
        ([SEARCH, SEARCH, CALC], (SEARCH, CALC), True, True),
    ],
)
def test_evaluate_agent_case(
    mock_agent,
    actual,
    expected,
    require_order,
    passed,
):
    mock_agent.return_value = make_response(actual)

    case = AgentEvalCase(
        case_id="test_case",
        question="Test question",
        expected_tools=expected,
        require_order=require_order,
    )

    result = agent_eval_runner.evaluate_agent_case(case)

    assert result.passed is passed
    assert result.actual_tools == actual
    assert result.expected_tools == list(expected)
    assert result.case_id == case.case_id
    assert result.question == case.question
    assert result.answer == "Test answer"


@pytest.mark.parametrize(
    "success_flags, expected_failures, passed",
    [
        ([True], 0, True),
        ([False], 1, True),
        ([False], 0, False),
        ([True], 1, False),
    ],
)
def test_expected_tool_failure(
    mock_agent,
    success_flags,
    expected_failures,
    passed,
):
    mock_agent.return_value = make_response(
        [CALC],
        success_flags,
    )

    case = AgentEvalCase(
        case_id="failure_case",
        question="Test question",
        expected_tools=(CALC,),
        expected_failure_count=expected_failures,
    )

    result = agent_eval_runner.evaluate_agent_case(case)

    assert result.failure_count_correct is passed
    assert result.passed is passed
    assert result.tool_success_rate == float(success_flags[0])


def test_execution_limits_forwarded(mock_agent):
    mock_agent.return_value = make_response([])

    case = AgentEvalCase("test", "Test question", ())

    agent_eval_runner.evaluate_agent_case(
        case,
        max_iterations=3,
        max_tool_calls=7,
    )

    mock_agent.assert_called_once_with(
        "Test question",
        max_iterations=3,
        max_tool_calls=7,
    )


def test_execution_metrics(mock_agent):
    mock_agent.return_value = make_response(
        [SEARCH, SEARCH, CALC],
        iterations=2,
    )

    case = AgentEvalCase(
        "test",
        "Test question",
        (SEARCH, CALC),
        require_order=True,
    )

    result = agent_eval_runner.evaluate_agent_case(case)

    assert result.iterations == 2
    assert result.excess_tool_calls == 1
    assert result.tool_success_rate == 1.0
    assert result.passed is True


def test_latency_measurement(mock_agent, monkeypatch):
    mock_agent.return_value = make_response([])

    mock_timer = Mock(side_effect=[10.0, 10.25])

    monkeypatch.setattr(
        agent_eval_runner.time,
        "perf_counter",
        mock_timer,
    )

    case = AgentEvalCase("test", "Test question", ())

    result = agent_eval_runner.evaluate_agent_case(case)

    assert result.latency_ms == pytest.approx(250.0)
    assert mock_timer.call_count == 2


def test_batch_evaluation(mock_agent):
    mock_agent.side_effect = [
        make_response([], iterations=0),
        make_response([CALC]),
    ]

    cases = [
        AgentEvalCase("direct", "Question 1", ()),
        AgentEvalCase("calc", "Question 2", (CALC,)),
    ]

    run = agent_eval_runner.evaluate_agent_cases(cases)

    assert run.total_cases == 2
    assert len(run.results) == 2
    assert len(run.failures) == 0
    assert all(r.passed for r in run.results)


def test_incorrect_evaluation_is_not_execution_failure(mock_agent):
    mock_agent.return_value = make_response([SEARCH])

    cases = [
        AgentEvalCase("calc", "Question", (CALC,)),
    ]

    run = agent_eval_runner.evaluate_agent_cases(cases)

    assert len(run.results) == 1
    assert len(run.failures) == 0
    assert run.results[0].passed is False


def test_batch_continues_after_failure(mock_agent, caplog):
    mock_agent.side_effect = [
        make_response([], iterations=0),
        LLMRequestError("API unavailable"),
        make_response([CALC]),
    ]

    cases = [
        AgentEvalCase("first", "Question 1", ()),
        AgentEvalCase("second", "Question 2", (SEARCH,)),
        AgentEvalCase("third", "Question 3", (CALC,)),
    ]

    run = agent_eval_runner.evaluate_agent_cases(cases)

    assert run.total_cases == 3
    assert len(run.results) == 2
    assert len(run.failures) == 1

    assert [r.case_id for r in run.results] == [
        "first",
        "third",
    ]

    failure = run.failures[0]

    assert failure.case_id == "second"
    assert failure.question == "Question 2"
    assert failure.error_type == "LLMRequestError"
    assert failure.error_message == "API unavailable"

    assert "second" in caplog.text
    assert "API unavailable" in caplog.text


def test_unexpected_error_propagates(mock_agent):
    mock_agent.side_effect = TypeError("Programming error")

    cases = [
        AgentEvalCase("test", "Question", ()),
    ]

    with pytest.raises(TypeError, match="Programming error"):
        agent_eval_runner.evaluate_agent_cases(cases)


def test_empty_batch(mock_agent):
    run = agent_eval_runner.evaluate_agent_cases([])

    assert run.total_cases == 0
    assert run.results == []
    assert run.failures == []

    mock_agent.assert_not_called()


def test_summary_mixed_results(mock_agent):
    mock_agent.side_effect = [
        make_response([], iterations=0),
        make_response([CALC], iterations=1),
        make_response([SEARCH], iterations=1),
        LLMRequestError("API unavailable"),
    ]

    cases = [
        AgentEvalCase("direct", "Q1", ()),
        AgentEvalCase("correct", "Q2", (CALC,)),
        AgentEvalCase("incorrect", "Q3", (CALC,)),
        AgentEvalCase("failed", "Q4", (SEARCH,)),
    ]

    run = agent_eval_runner.evaluate_agent_cases(cases)
    summary = agent_eval_runner.summarize_agent_results(run)

    assert summary["total_cases"] == 4
    assert summary["completed_cases"] == 3
    assert summary["failed_cases"] == 1

    assert summary["execution_success_rate"] == pytest.approx(0.75)
    assert summary["pass_rate"] == pytest.approx(0.5)

    assert summary["tool_selection_accuracy"] == pytest.approx(2 / 3)
    assert summary["tool_sequence_accuracy"] == 1.0
    assert summary["failure_count_accuracy"] == 1.0
    assert summary["mean_tool_success_rate"] == 1.0
    assert summary["mean_excess_tool_calls"] == 0
    assert summary["mean_iterations"] == pytest.approx(2 / 3)
    assert summary["mean_latency_ms"] >= 0


@pytest.mark.parametrize("num_failures", [0, 3])
def test_summary_no_completed_cases(num_failures):
    run = agent_eval_runner.AgentEvalRun(
        results=[],
        failures=[
            agent_eval_runner.AgentEvalFailure(
                case_id=f"case_{i}",
                question="Question",
                error_type="LLMRequestError",
                error_message="API unavailable",
            )
            for i in range(num_failures)
        ],
    )

    summary = agent_eval_runner.summarize_agent_results(run)

    assert summary["total_cases"] == num_failures
    assert summary["completed_cases"] == 0
    assert summary["failed_cases"] == num_failures
    assert summary["execution_success_rate"] == 0.0
    assert summary["pass_rate"] == 0.0

    for key in (
        "tool_selection_accuracy",
        "tool_sequence_accuracy",
        "failure_count_accuracy",
        "mean_tool_success_rate",
        "mean_excess_tool_calls",
        "mean_iterations",
        "mean_latency_ms",
    ):
        assert summary[key] is None
