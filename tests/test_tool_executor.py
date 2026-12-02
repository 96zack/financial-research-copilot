import json
from dataclasses import asdict
from unittest.mock import Mock

import pytest
from jsonschema import SchemaError

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
    execute_tool_call,
    execute_tool_calls,
    parse_tool_arguments,
    validate_tool_arguments,
)
from financial_research_copilot.tools.registry import (
    TOOL_REGISTRY,
    ToolSpec,
    get_tool,
)
from financial_research_copilot.tools.tool_call import ToolCall


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"old_value":100,"new_value":120}', {"old_value": 100, "new_value": 120}),
        ("{}", {}),
        ('{"value":null}', {"value": None}),
        ('{"value":true}', {"value": True}),
        ('{"value":100.5}', {"value": 100.5}),
    ],
)
def test_parse_valid_arguments(raw, expected):
    assert parse_tool_arguments(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "invalid json",
        '{"old_value":100,}',
        '{"old_value":',
    ],
)
def test_parse_malformed_json(raw):
    with pytest.raises(InvalidInputError) as exc_info:
        parse_tool_arguments(raw)

    assert isinstance(
        exc_info.value.__cause__,
        json.JSONDecodeError,
    )


@pytest.mark.parametrize(
    "raw",
    ["[]", "[100,120]", "null", "42", "true", '"hello"'],
)
def test_parse_non_object_json(raw):
    with pytest.raises(InvalidInputError):
        parse_tool_arguments(raw)


@pytest.fixture
def calculator_tool():
    return get_tool("calculate_percentage_change")


@pytest.mark.parametrize(
    "arguments",
    [
        {"old_value": 100, "new_value": 120},
        {"old_value": 100.5, "new_value": 120.5},
        {"old_value": -100, "new_value": -50},
        {"old_value": 0, "new_value": 120},
    ],
)
def test_validate_valid_arguments(calculator_tool, arguments):
    assert validate_tool_arguments(calculator_tool, arguments) is None


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"old_value": 100},
        {"new_value": 120},
        {"old_value": "100", "new_value": 120},
        {"old_value": 100, "new_value": "120"},
        {"old_value": True, "new_value": 120},
        {"old_value": 100, "new_value": False},
        {"old_value": None, "new_value": 120},
        {"old_value": [], "new_value": 120},
        {"old_value": {}, "new_value": 120},
        {"old_value": 100, "new_value": 120, "extra": 1},
    ],
)
def test_validate_invalid_arguments(calculator_tool, arguments):
    with pytest.raises(
        InvalidInputError,
        match="calculate_percentage_change",
    ):
        validate_tool_arguments(calculator_tool, arguments)


def test_invalid_schema_is_programming_error():
    tool = ToolSpec(
        name="broken_tool",
        schema={
            "parameters": {
                "type": "invalid_type",
            },
        },
        handler=lambda: None,
    )

    with pytest.raises(SchemaError):
        validate_tool_arguments(tool, {})


def make_tool_call(
    arguments='{"old_value":100,"new_value":120}',
    name="calculate_percentage_change",
    call_id="call_123",
):
    return ToolCall(
        call_id=call_id,
        name=name,
        arguments=arguments,
    )


def test_execute_successful_tool_call():
    result = execute_tool_call(make_tool_call())

    assert isinstance(result, ToolExecutionResult)
    assert result.call_id == "call_123"
    assert result.name == "calculate_percentage_change"
    assert result.success is True
    assert result.output == pytest.approx(20.0)
    assert result.error_type is None
    assert result.error_message is None


@pytest.mark.parametrize(
    "arguments",
    [
        "invalid json",
        "[]",
        "{}",
        '{"old_value":100}',
        '{"old_value":"100","new_value":120}',
        '{"old_value":true,"new_value":120}',
        '{"old_value":0,"new_value":120}',
        '{"old_value":100,"new_value":120,"extra":1}',
    ],
)
def test_execute_invalid_arguments(arguments):
    result = execute_tool_call(make_tool_call(arguments=arguments))

    assert result.success is False
    assert result.output is None
    assert result.error_type == "InvalidInputError"
    assert result.error_message
    assert result.call_id == "call_123"


def test_execute_unknown_tool():
    result = execute_tool_call(make_tool_call(name="unknown_tool"))

    assert result.success is False
    assert result.error_type == "InvalidInputError"
    assert "Unknown tool" in result.error_message
    assert result.name == "unknown_tool"


def test_invalid_arguments_do_not_execute_handler(monkeypatch):
    handler = Mock()

    original_tool = get_tool("calculate_percentage_change")

    mock_tool = ToolSpec(
        name=original_tool.name,
        schema=original_tool.schema,
        handler=handler,
    )

    monkeypatch.setitem(
        TOOL_REGISTRY,
        original_tool.name,
        mock_tool,
    )

    result = execute_tool_call(make_tool_call(arguments='{"old_value":100}'))

    assert result.success is False
    handler.assert_not_called()


def test_unexpected_handler_error_propagates(monkeypatch):
    handler = Mock(side_effect=TypeError("Unexpected programming error"))

    original_tool = get_tool("calculate_percentage_change")

    mock_tool = ToolSpec(
        name=original_tool.name,
        schema=original_tool.schema,
        handler=handler,
    )

    monkeypatch.setitem(
        TOOL_REGISTRY,
        original_tool.name,
        mock_tool,
    )

    with pytest.raises(
        TypeError,
        match="Unexpected programming error",
    ):
        execute_tool_call(make_tool_call())

    handler.assert_called_once_with(
        old_value=100,
        new_value=120,
    )


def test_execute_empty_batch():
    assert execute_tool_calls([]) == []


def test_execute_successful_batch():
    calls = [
        make_tool_call(
            call_id="call_1",
            arguments='{"old_value":100,"new_value":120}',
        ),
        make_tool_call(
            call_id="call_2",
            arguments='{"old_value":80,"new_value":72}',
        ),
    ]

    results = execute_tool_calls(calls)

    assert len(results) == 2
    assert all(result.success for result in results)

    assert [result.call_id for result in results] == [
        "call_1",
        "call_2",
    ]

    assert [result.output for result in results] == pytest.approx([20.0, -10.0])


def test_execute_mixed_success_failure_batch():
    calls = [
        make_tool_call(
            call_id="call_1",
            arguments='{"old_value":100,"new_value":120}',
        ),
        make_tool_call(
            call_id="call_2",
            arguments='{"old_value":0,"new_value":150}',
        ),
        make_tool_call(
            call_id="call_3",
            arguments='{"old_value":80,"new_value":72}',
        ),
    ]

    results = execute_tool_calls(calls)

    assert len(results) == 3

    assert [result.call_id for result in results] == [
        "call_1",
        "call_2",
        "call_3",
    ]

    assert [result.success for result in results] == [
        True,
        False,
        True,
    ]

    assert results[0].output == pytest.approx(20.0)
    assert results[1].error_type == "InvalidInputError"
    assert results[2].output == pytest.approx(-10.0)


@pytest.mark.parametrize(
    "arguments",
    [
        '{"old_value":100,"new_value":120}',
        '{"old_value":0,"new_value":120}',
    ],
)
def test_execution_result_is_json_serializable(arguments):
    result = execute_tool_call(make_tool_call(arguments=arguments))

    serialized = json.dumps(asdict(result), allow_nan=False)
    restored = json.loads(serialized)

    assert restored == asdict(result)
