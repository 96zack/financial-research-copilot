from financial_research_copilot.tools.executor import (
    ToolExecutionResult,
)


def tool_selection_correct(
    actual_tools: list[str],
    expected_tools: list[str],
) -> bool:
    set(actual_tools)
    return set(actual_tools) == set(expected_tools)


def tool_sequence_correct(
    actual_tools: list[str],
    expected_tools: list[str],
) -> bool:
    if not expected_tools:
        return True

    expected_id = 0
    for actual in actual_tools:
        if actual == expected_tools[expected_id]:
            expected_id = expected_id + 1

            if expected_id == len(expected_tools):
                return True

    return False


def tool_success_rate(
    results: list[ToolExecutionResult],
) -> float:
    if not results:
        return 1.0
    success_count = 0
    for t in results:
        success_count = success_count + t.success
    return success_count / len(results)


def excess_tool_calls(
    actual_tools: list[str],
    expected_tools: list[str],
) -> int:
    return max(0, len(actual_tools) - len(expected_tools))
