import json

import pytest

from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
)
from financial_research_copilot.tools.serialization import (
    serialize_tool_result,
    serialize_tool_results,
)


def test_serialize_successful_result():
    result = ToolExecutionResult(
        call_id="call_123",
        name="calculate_percentage_change",
        success=True,
        output=20.0,
    )

    serialized = serialize_tool_result(result)

    assert serialized["type"] == "function_call_output"
    assert serialized["call_id"] == "call_123"
    assert isinstance(serialized["output"], str)
    assert json.loads(serialized["output"]) == {
        "success": True,
        "output": 20.0,
    }


def test_serialize_failed_result():
    result = ToolExecutionResult(
        call_id="call_456",
        name="calculate_percentage_change",
        success=False,
        error_type="InvalidInputError",
        error_message="old value is zero",
    )

    serialized = serialize_tool_result(result)

    assert serialized["type"] == "function_call_output"
    assert serialized["call_id"] == "call_456"
    assert json.loads(serialized["output"]) == {
        "success": False,
        "error_type": "InvalidInputError",
        "error_message": "old value is zero",
    }


@pytest.mark.parametrize(
    "output",
    [
        20.0,
        0,
        False,
        None,
        "",
        [],
        {},
        {"filing_date": "2026-11-03"},
        [{"chunk_id": "chunk-1", "score": 0.85}],
        {"text": "苹果公司的财务报告"},
    ],
)
def test_serialize_preserves_output(output):
    result = ToolExecutionResult(
        call_id="call_123",
        name="test_tool",
        success=True,
        output=output,
    )

    serialized = serialize_tool_result(result)
    payload = json.loads(serialized["output"])

    assert payload["output"] == output
    assert type(payload["output"]) is type(output)


@pytest.mark.parametrize(
    "output",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        {"score": float("nan")},
    ],
)
def test_serialize_rejects_nonfinite_output(output):
    result = ToolExecutionResult(
        call_id="call_123",
        name="test_tool",
        success=True,
        output=output,
    )

    with pytest.raises(ValueError):
        serialize_tool_result(result)


def test_serialize_rejects_unsupported_type():
    result = ToolExecutionResult(
        call_id="call_123",
        name="test_tool",
        success=True,
        output=object(),
    )

    with pytest.raises(TypeError):
        serialize_tool_result(result)


def test_serialize_preserves_unicode():
    result = ToolExecutionResult(
        call_id="call_123",
        name="search_filings",
        success=True,
        output="苹果公司",
    )

    serialized = serialize_tool_result(result)

    assert "苹果公司" in serialized["output"]


def test_serialize_empty_results():
    assert serialize_tool_results([]) == []


def test_serialize_multiple_results():
    results = [
        ToolExecutionResult(
            call_id="call_1",
            name="search_filings",
            success=True,
            output=[{"text": "Gross margin discussion"}],
        ),
        ToolExecutionResult(
            call_id="call_2",
            name="get_latest_filing",
            success=False,
            error_type="RetrievalError",
            error_message="SEC unavailable",
        ),
        ToolExecutionResult(
            call_id="call_3",
            name="calculate_percentage_change",
            success=True,
            output=20.0,
        ),
    ]

    serialized = serialize_tool_results(results)

    assert len(serialized) == 3

    assert [item["call_id"] for item in serialized] == [
        "call_1",
        "call_2",
        "call_3",
    ]

    assert serialized == [serialize_tool_result(result) for result in results]

    payloads = [json.loads(item["output"]) for item in serialized]

    assert [payload["success"] for payload in payloads] == [
        True,
        False,
        True,
    ]
