import logging
from unittest.mock import MagicMock, call, patch

import pytest

from financial_research_copilot.generation.retry import (
    calculate_backoff,
    execute_with_retry,
)


@pytest.mark.parametrize(
    "retry_index, expected",
    [
        (0, 1.0),
        (1, 2.0),
        (2, 4.0),
        (3, 8.0),
        (4, 16.0),
    ],
)
def test_calculate_backoff_exponential(retry_index, expected):
    assert calculate_backoff(
        retry_index=retry_index,
        jitter=False,
    ) == pytest.approx(expected)


def test_calculate_backoff_max_delay():
    result = calculate_backoff(
        retry_index=10,
        base_delay=1.0,
        max_delay=30.0,
        jitter=False,
    )

    assert result == 30.0


def test_calculate_backoff_with_jitter():
    with patch(
        "financial_research_copilot.generation.retry.random.uniform",
        return_value=2.5,
    ) as mock_uniform:
        result = calculate_backoff(
            retry_index=2,
            jitter=True,
        )

    assert result == 2.5
    mock_uniform.assert_called_once_with(0, 4.0)


@pytest.mark.parametrize(
    "kwargs, expected_message",
    [
        (
            {"retry_index": -1},
            "retry index should be positive",
        ),
        (
            {"retry_index": 0, "base_delay": 0},
            "base delay should be larger than 0",
        ),
        (
            {"retry_index": 0, "base_delay": -1},
            "base delay should be larger than 0",
        ),
        (
            {"retry_index": 0, "max_delay": 0},
            "max delay should be larger than 0",
        ),
        (
            {"retry_index": 0, "max_delay": -1},
            "max delay should be larger than 0",
        ),
    ],
)
def test_calculate_backoff_invalid_inputs(kwargs, expected_message):
    with pytest.raises(ValueError, match=expected_message):
        calculate_backoff(**kwargs)


def test_execute_with_retry_immediate_success():
    operation = MagicMock(return_value="Success")

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        result = execute_with_retry(
            operation=operation,
            retryable_exceptions=(ConnectionError,),
        )

    assert result == "Success"
    operation.assert_called_once()
    mock_sleep.assert_not_called()


def test_execute_with_retry_eventual_success():
    operation = MagicMock(
        side_effect=[
            ConnectionError("Failure 1"),
            ConnectionError("Failure 2"),
            "Success",
        ]
    )

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        result = execute_with_retry(
            operation=operation,
            retryable_exceptions=(ConnectionError,),
            max_attempts=3,
            jitter=False,
        )

    assert result == "Success"
    assert operation.call_count == 3
    assert mock_sleep.call_args_list == [call(1.0), call(2.0)]


def test_execute_with_retry_exhausted():
    error = ConnectionError("Network failure")
    operation = MagicMock(side_effect=error)

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(ConnectionError) as exc_info:
            execute_with_retry(
                operation=operation,
                retryable_exceptions=(ConnectionError,),
                max_attempts=3,
                jitter=False,
            )

    assert exc_info.value is error
    assert operation.call_count == 3
    assert mock_sleep.call_args_list == [call(1.0), call(2.0)]


def test_execute_with_retry_non_retryable_error():
    error = ValueError("Invalid request")
    operation = MagicMock(side_effect=error)

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(ValueError) as exc_info:
            execute_with_retry(
                operation=operation,
                retryable_exceptions=(ConnectionError,),
                max_attempts=3,
                jitter=False,
            )

    assert exc_info.value is error
    operation.assert_called_once()
    mock_sleep.assert_not_called()


def test_execute_with_retry_single_attempt():
    error = ConnectionError("Network failure")
    operation = MagicMock(side_effect=error)

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(ConnectionError) as exc_info:
            execute_with_retry(
                operation=operation,
                retryable_exceptions=(ConnectionError,),
                max_attempts=1,
                jitter=False,
            )

    assert exc_info.value is error
    operation.assert_called_once()
    mock_sleep.assert_not_called()


def test_execute_with_retry_invalid_max_attempts():
    operation = MagicMock()

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(
            ValueError,
            match="max attempts should be at least 1",
        ):
            execute_with_retry(
                operation=operation,
                retryable_exceptions=(ConnectionError,),
                max_attempts=0,
            )

    operation.assert_not_called()
    mock_sleep.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_delay": 0},
        {"base_delay": -1},
        {"max_delay": 0},
        {"max_delay": -1},
    ],
)
def test_execute_with_retry_invalid_delays(kwargs):
    operation = MagicMock()

    with pytest.raises(ValueError):
        execute_with_retry(
            operation=operation,
            retryable_exceptions=(ConnectionError,),
            **kwargs,
        )

    operation.assert_not_called()


def test_execute_with_retry_respects_predicate():
    error = ConnectionError("Network failure")
    operation = MagicMock(side_effect=error)
    predicate = MagicMock(return_value=False)

    with patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep:
        with pytest.raises(ConnectionError) as exc_info:
            execute_with_retry(
                operation=operation,
                retryable_exceptions=(ConnectionError,),
                max_attempts=3,
                should_retry=predicate,
            )

    assert exc_info.value is error
    operation.assert_called_once()
    predicate.assert_called_once_with(error)
    mock_sleep.assert_not_called()


def test_execute_with_retry_logs_recovery(caplog):
    operation = MagicMock(
        side_effect=[
            ConnectionError("Temporary failure"),
            "success",
        ]
    )

    with (
        patch("financial_research_copilot.generation.retry.time.sleep"),
        caplog.at_level(logging.INFO),
    ):
        result = execute_with_retry(
            operation=operation,
            retryable_exceptions=(ConnectionError,),
            max_attempts=3,
            jitter=False,
        )

    assert result == "success"

    assert len(caplog.records) == 2

    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.records[1].levelno == logging.INFO

    assert "Attempt 1/3 failed" in caplog.messages[0]
    assert "ConnectionError" in caplog.messages[0]
    assert "Retrying in 1.00 seconds" in caplog.messages[0]

    assert "Operation succeeded after 2 attempts" in caplog.messages[1]


def test_execute_with_retry_logs_exhaustion(caplog):
    # TODO 1: Mock an operation that always raises
    # ConnectionError.
    operation = MagicMock(side_effect=ConnectionError("Persistent failure"))

    # TODO 2: Mock time.sleep and capture logs
    # at INFO level.
    # TODO 3: Use pytest.raises and execute the
    # operation with max_attempts=3.
    # TODO 4: Verify that three log records exist:
    # WARNING, WARNING, ERROR.
    with (
        patch("financial_research_copilot.generation.retry.time.sleep") as mock_sleep,
        caplog.at_level(logging.INFO),
    ):
        with pytest.raises(ConnectionError):
            execute_with_retry(
                operation=operation,
                retryable_exceptions=(ConnectionError,),
                max_attempts=3,
                jitter=False,
            )
    # TODO 4: Verify that three log records exist:
    # WARNING, WARNING, ERROR.
    assert len(caplog.records) == 3

    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.records[1].levelno == logging.WARNING
    assert caplog.records[2].levelno == logging.ERROR

    # TODO 5: Verify the final message contains
    assert "Retry budget exhausted after 3 attempts" in caplog.messages[2]
    assert operation.call_count == 3
    assert mock_sleep.call_count == 2


def test_execute_with_retry_no_logs_on_immediate_success(caplog):
    # TODO 1: Mock a successful operation.
    operation = MagicMock(return_value="success")

    # TODO 2: Capture logs at INFO level.
    # TODO 3: Execute the operation.
    with caplog.at_level(logging.INFO):
        result = execute_with_retry(
            operation=operation,
            retryable_exceptions=(ConnectionError,),
            max_attempts=3,
            jitter=False,
        )

    # TODO 4: Verify the returned result.
    assert result == "success"

    # TODO 5: Verify no log records were emitted.
    assert len(caplog.records) == 0
    operation.assert_called_once()
