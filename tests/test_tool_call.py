from types import SimpleNamespace

from financial_research_copilot.tools.tool_call import (
    ToolCall,
    extract_tool_calls,
)


def make_function_call(
    call_id="call_123",
    name="calculate_percentage_change",
    arguments='{"old_value":100,"new_value":120}',
):
    return SimpleNamespace(
        type="function_call",
        call_id=call_id,
        name=name,
        arguments=arguments,
    )


def test_extract_empty_response():
    response = SimpleNamespace(output=[])

    assert extract_tool_calls(response) == []


def test_extract_text_only_response():
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="message"),
        ]
    )

    assert extract_tool_calls(response) == []


def test_extract_single_tool_call():
    response = SimpleNamespace(output=[make_function_call()])

    assert extract_tool_calls(response) == [
        ToolCall(
            call_id="call_123",
            name="calculate_percentage_change",
            arguments='{"old_value":100,"new_value":120}',
        )
    ]


def test_extract_multiple_tool_calls():
    response = SimpleNamespace(
        output=[
            make_function_call(call_id="call_1"),
            make_function_call(call_id="call_2"),
        ]
    )

    calls = extract_tool_calls(response)

    assert len(calls) == 2
    assert [call.call_id for call in calls] == [
        "call_1",
        "call_2",
    ]


def test_extract_mixed_output():
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="reasoning"),
            make_function_call(call_id="call_1"),
            SimpleNamespace(type="message"),
            make_function_call(call_id="call_2"),
        ]
    )

    calls = extract_tool_calls(response)

    assert len(calls) == 2
    assert [call.call_id for call in calls] == [
        "call_1",
        "call_2",
    ]


def test_extract_preserves_invalid_json():
    response = SimpleNamespace(
        output=[
            make_function_call(arguments="invalid json"),
        ]
    )

    calls = extract_tool_calls(response)

    assert calls[0].arguments == "invalid json"


def test_extract_preserves_unknown_tool_name():
    response = SimpleNamespace(
        output=[
            make_function_call(name="unknown_tool"),
        ]
    )

    calls = extract_tool_calls(response)

    assert calls[0].name == "unknown_tool"
