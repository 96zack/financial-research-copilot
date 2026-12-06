import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from financial_research_copilot.agents import financial_agent
from financial_research_copilot.exceptions import (
    AgentExecutionLimitError,
    InvalidInputError,
    ResponseValidationError,
)


def make_tool_call(call_id, old_value, new_value):
    return SimpleNamespace(
        type="function_call",
        call_id=call_id,
        name="calculate_percentage_change",
        arguments=json.dumps(
            {
                "old_value": old_value,
                "new_value": new_value,
            }
        ),
    )


def make_response(response_id, calls=None, answer=""):
    return SimpleNamespace(
        id=response_id,
        output=calls or [],
        output_text=answer,
        status="completed",
    )


@pytest.fixture
def mock_llm(monkeypatch):
    generate = Mock()
    continuation = Mock()

    monkeypatch.setattr(
        financial_agent,
        "generate_tool_response",
        generate,
    )
    monkeypatch.setattr(
        financial_agent,
        "continue_tool_response",
        continuation,
    )

    return generate, continuation


def test_direct_answer(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        answer="Gross margin measures profitability.",
    )

    result = financial_agent.run_agent("What is gross margin?")

    assert result.answer == ("Gross margin measures profitability.")
    assert result.response_id == "resp_1"
    assert result.iterations == 0
    assert result.tool_results == []

    generate.assert_called_once()
    continuation.assert_not_called()


def test_single_tool_iteration(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    continuation.return_value = make_response(
        "resp_2",
        answer="Revenue increased by 20%.",
    )

    result = financial_agent.run_agent("Calculate revenue growth.")

    assert result.answer == "Revenue increased by 20%."
    assert result.response_id == "resp_2"
    assert result.iterations == 1
    assert len(result.tool_results) == 1

    tool_result = result.tool_results[0]

    assert tool_result.success is True
    assert tool_result.output == pytest.approx(20.0)

    continuation.assert_called_once_with(
        "resp_1",
        [tool_result],
    )


def test_multiple_tools_in_one_iteration(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1", 100, 120),
            make_tool_call("call_2", 80, 72),
        ],
    )

    continuation.return_value = make_response(
        "resp_2",
        answer="Revenue rose and expenses declined.",
    )

    result = financial_agent.run_agent("Calculate both changes.")

    assert result.iterations == 1
    assert len(result.tool_results) == 2

    assert result.tool_results[0].output == pytest.approx(20)
    assert result.tool_results[1].output == pytest.approx(-10)

    continuation.assert_called_once_with(
        "resp_1",
        result.tool_results,
    )


def test_multiple_iterations(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    continuation.side_effect = [
        make_response(
            "resp_2",
            calls=[make_tool_call("call_2", 20, 25)],
        ),
        make_response(
            "resp_3",
            answer="The final result is 25%.",
        ),
    ]

    result = financial_agent.run_agent("Perform successive calculations.")

    assert result.iterations == 2
    assert result.response_id == "resp_3"
    assert len(result.tool_results) == 2

    assert result.tool_results[0].output == pytest.approx(20)
    assert result.tool_results[1].output == pytest.approx(25)

    first_call, second_call = continuation.call_args_list

    assert first_call.args == (
        "resp_1",
        [result.tool_results[0]],
    )

    assert second_call.args == (
        "resp_2",
        [result.tool_results[1]],
    )


def test_failed_tool_execution(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 0, 100)],
    )

    continuation.return_value = make_response(
        "resp_2",
        answer="Percentage change is undefined.",
    )

    result = financial_agent.run_agent("Calculate percentage change from zero.")

    assert result.iterations == 1
    assert len(result.tool_results) == 1

    failed_result = result.tool_results[0]

    assert failed_result.success is False
    assert failed_result.error_type == "InvalidInputError"

    continuation.assert_called_once_with(
        "resp_1",
        [failed_result],
    )


def test_agent_finishes_at_iteration_limit(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    continuation.return_value = make_response(
        "resp_2",
        answer="Revenue increased by 20%.",
    )

    result = financial_agent.run_agent(
        "Calculate growth.",
        max_iterations=1,
    )

    assert result.iterations == 1
    assert result.answer == "Revenue increased by 20%."


def test_agent_exhausts_iteration_limit(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    continuation.return_value = make_response(
        "resp_2",
        calls=[make_tool_call("call_2", 20, 25)],
    )

    with pytest.raises(
        AgentExecutionLimitError,
        match="iteration limit",
    ):
        financial_agent.run_agent(
            "Keep calculating.",
            max_iterations=1,
        )

    assert continuation.call_count == 1


def test_zero_iterations_allows_direct_answer(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        answer="A direct answer.",
    )

    result = financial_agent.run_agent(
        "Explain gross margin.",
        max_iterations=0,
    )

    assert result.iterations == 0
    continuation.assert_not_called()


def test_zero_iterations_rejects_tool_calls(
    mock_llm,
    monkeypatch,
):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    executor = Mock()

    monkeypatch.setattr(
        financial_agent,
        "execute_tool_calls",
        executor,
    )

    with pytest.raises(AgentExecutionLimitError):
        financial_agent.run_agent(
            "Calculate growth.",
            max_iterations=0,
        )

    executor.assert_not_called()
    continuation.assert_not_called()


@pytest.mark.parametrize("question", ["", " ", "\n"])
def test_reject_blank_question(mock_llm, question):
    generate, continuation = mock_llm

    with pytest.raises(InvalidInputError):
        financial_agent.run_agent(question)

    generate.assert_not_called()
    continuation.assert_not_called()


def test_reject_negative_iterations(mock_llm):
    generate, continuation = mock_llm

    with pytest.raises(InvalidInputError):
        financial_agent.run_agent(
            "Calculate growth.",
            max_iterations=-1,
        )

    generate.assert_not_called()
    continuation.assert_not_called()


@pytest.mark.parametrize("answer", ["", " ", "\n"])
def test_reject_empty_final_answer(mock_llm, answer):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        answer=answer,
    )

    with pytest.raises(
        ResponseValidationError,
        match="empty answer",
    ):
        financial_agent.run_agent("Explain gross margin.")

    continuation.assert_not_called()


def test_reject_negative_tool_budget(mock_llm):
    generate, continuation = mock_llm

    with pytest.raises(InvalidInputError):
        financial_agent.run_agent(
            "Calculate growth.",
            max_tool_calls=-1,
        )

    generate.assert_not_called()
    continuation.assert_not_called()


def test_zero_tool_budget_allows_direct_answer(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        answer="A direct answer.",
    )

    result = financial_agent.run_agent(
        "Explain gross margin.",
        max_tool_calls=0,
    )

    assert result.iterations == 0
    assert result.tool_results == []
    continuation.assert_not_called()


@pytest.mark.parametrize("budget", [0, 1])
def test_reject_entire_batch_over_budget(mock_llm, monkeypatch, budget):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1", 100, 120),
            make_tool_call("call_2", 80, 90),
        ],
    )

    executor = Mock()

    monkeypatch.setattr(
        financial_agent,
        "execute_tool_calls",
        executor,
    )

    with pytest.raises(
        AgentExecutionLimitError,
        match="tool-call budget",
    ):
        financial_agent.run_agent(
            "Calculate both changes.",
            max_tool_calls=budget,
        )

    executor.assert_not_called()
    continuation.assert_not_called()


def test_exact_tool_budget_allows_final_answer(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[
            make_tool_call("call_1", 100, 120),
            make_tool_call("call_2", 80, 90),
        ],
    )

    continuation.return_value = make_response(
        "resp_2",
        answer="Both calculations completed.",
    )

    result = financial_agent.run_agent(
        "Calculate both changes.",
        max_tool_calls=2,
    )

    assert result.iterations == 1
    assert len(result.tool_results) == 2
    assert result.answer == "Both calculations completed."


def test_budget_accumulates_across_iterations(mock_llm, monkeypatch):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    continuation.return_value = make_response(
        "resp_2",
        calls=[
            make_tool_call("call_2", 20, 25),
            make_tool_call("call_3", 50, 60),
        ],
    )

    executor = Mock(wraps=financial_agent.execute_tool_calls)

    monkeypatch.setattr(
        financial_agent,
        "execute_tool_calls",
        executor,
    )

    with pytest.raises(AgentExecutionLimitError):
        financial_agent.run_agent(
            "Perform successive calculations.",
            max_tool_calls=2,
        )

    assert executor.call_count == 1
    assert continuation.call_count == 1


def test_failed_calls_count_toward_budget(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 0, 100)],
    )

    continuation.return_value = make_response(
        "resp_2",
        calls=[make_tool_call("call_2", 100, 120)],
    )

    with pytest.raises(AgentExecutionLimitError):
        financial_agent.run_agent(
            "Calculate percentage change.",
            max_tool_calls=1,
        )

    assert continuation.call_count == 1

    first_results = continuation.call_args.args[1]

    assert len(first_results) == 1
    assert first_results[0].success is False


def test_validate_completed_response():
    response = make_response(
        "resp_1",
        answer="Completed answer.",
    )

    assert financial_agent.validate_agent_response(response) is None


@pytest.mark.parametrize(
    "status",
    [
        "incomplete",
        "failed",
        "cancelled",
        "queued",
        "in_progress",
        None,
    ],
)
def test_reject_noncompleted_response(status):
    response = make_response("resp_1")
    response.status = status

    with pytest.raises(
        ResponseValidationError,
        match=f"Unexpected response status: {status}",
    ):
        financial_agent.validate_agent_response(response)


def test_incomplete_initial_response(mock_llm, monkeypatch):
    generate, continuation = mock_llm

    response = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )
    response.status = "incomplete"

    generate.return_value = response

    extractor = Mock()
    executor = Mock()

    monkeypatch.setattr(
        financial_agent,
        "extract_tool_calls",
        extractor,
    )

    monkeypatch.setattr(
        financial_agent,
        "execute_tool_calls",
        executor,
    )

    with pytest.raises(ResponseValidationError):
        financial_agent.run_agent("Calculate growth.")

    extractor.assert_not_called()
    executor.assert_not_called()
    continuation.assert_not_called()


def test_incomplete_continuation_response(mock_llm):
    generate, continuation = mock_llm

    generate.return_value = make_response(
        "resp_1",
        calls=[make_tool_call("call_1", 100, 120)],
    )

    response = make_response(
        "resp_2",
        answer="This is a partial answer.",
    )
    response.status = "incomplete"

    continuation.return_value = response

    with pytest.raises(
        ResponseValidationError,
        match="incomplete",
    ):
        financial_agent.run_agent("Calculate growth.")

    assert continuation.call_count == 1
