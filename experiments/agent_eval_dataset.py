from dataclasses import dataclass


@dataclass(frozen=True)
class AgentEvalCase:
    case_id: str
    question: str
    expected_tools: tuple[str, ...]
    require_order: bool = False
    expected_failure_count: int = 0


AGENT_EVAL_CASES: list[AgentEvalCase] = [
    AgentEvalCase(
        case_id="direct_answer",
        question=("What is the difference between gross margin and operating margin?"),
        expected_tools=(),
    ),
    AgentEvalCase(
        case_id="calculator",
        question="Calculate the percentage change from 391 to 416.",
        expected_tools=("calculate_percentage_change",),
    ),
    AgentEvalCase(
        case_id="filing_search",
        question=(
            "According to Apple's indexed 10-K, "
            "what drove the change in gross margin in 2026?"
        ),
        expected_tools=("search_filings",),
    ),
    AgentEvalCase(
        case_id="multiple_tools",
        question=(
            "Retrieve Apple's latest 10-K metadata using CIK 320193 "
            "and summarize the supply chain risks from the "
            "locally indexed filing."
        ),
        expected_tools=(
            "get_latest_filing",
            "search_filings",
        ),
    ),
    AgentEvalCase(
        case_id="dependent_tools",
        question=(
            "Use search_filings to find Apple's total gross margin "
            "percentages for 2025 and 2026. Then use the calculator "
            "to compute the relative percentage change. Explain "
            "the difference between the relative change and the "
            "percentage-point change."
        ),
        expected_tools=(
            "search_filings",
            "calculate_percentage_change",
        ),
        require_order=True,
    ),
    AgentEvalCase(
        case_id="tool_failure",
        question=(
            "Use the calculator to calculate the percentage change from 0 to 100."
        ),
        expected_tools=("calculate_percentage_change",),
        expected_failure_count=1,
    ),
]
