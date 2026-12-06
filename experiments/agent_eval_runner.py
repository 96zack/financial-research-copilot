import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from experiments.agent_eval_dataset import AGENT_EVAL_CASES, AgentEvalCase
from financial_research_copilot.agents.financial_agent import run_agent
from financial_research_copilot.evaluation.agent_metrics import (
    excess_tool_calls,
    tool_selection_correct,
    tool_sequence_correct,
    tool_success_rate,
)
from financial_research_copilot.exceptions import (
    CopilotError,
)
from financial_research_copilot.observability.logging_config import (
    configure_logging,
)
from financial_research_copilot.tools.filing_search import (
    MAX_CONTEXT_CHARS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentEvalResult:
    case_id: str
    question: str
    answer: str
    expected_tools: list[str]
    actual_tools: list[str]
    selection_correct: bool
    sequence_correct: bool
    failure_count_correct: bool
    tool_success_rate: float
    excess_tool_calls: int
    iterations: int
    latency_ms: float
    passed: bool


@dataclass(frozen=True)
class AgentEvalFailure:
    case_id: str
    question: str
    error_type: str
    error_message: str


@dataclass(frozen=True)
class AgentEvalRun:
    results: list[AgentEvalResult]
    failures: list[AgentEvalFailure]

    @property
    def total_cases(self) -> int:
        return len(self.results) + len(self.failures)


def evaluate_agent_case(
    case: AgentEvalCase,
    max_iterations: int = 5,
    max_tool_calls: int = 10,
) -> AgentEvalResult:

    start = time.perf_counter()

    result = run_agent(
        case.question,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    actual_tools = [t.name for t in result.tool_results]
    expected_tools = list(case.expected_tools)

    selection_correct = tool_selection_correct(actual_tools, expected_tools)

    sequence_correct = (
        tool_sequence_correct(actual_tools, expected_tools)
        if case.require_order
        else True
    )

    failure_count = sum(not t.success for t in result.tool_results)

    failure_count_correct = failure_count == case.expected_failure_count
    return AgentEvalResult(
        case_id=case.case_id,
        question=case.question,
        answer=result.answer,
        expected_tools=expected_tools,
        actual_tools=actual_tools,
        selection_correct=selection_correct,
        sequence_correct=sequence_correct,
        failure_count_correct=failure_count_correct,
        tool_success_rate=tool_success_rate(result.tool_results),
        excess_tool_calls=excess_tool_calls(actual_tools, expected_tools),
        iterations=result.iterations,
        latency_ms=elapsed_ms,
        passed=(selection_correct and sequence_correct and failure_count_correct),
    )


def evaluate_agent_cases(
    cases: list[AgentEvalCase],
    max_iterations: int = 5,
    max_tool_calls: int = 10,
) -> AgentEvalRun:
    results = []
    failures = []
    for case in cases:
        try:
            result = evaluate_agent_case(
                case=case, max_iterations=max_iterations, max_tool_calls=max_tool_calls
            )
            results.append(result)

        except CopilotError as error:
            failures.append(
                AgentEvalFailure(
                    case_id=case.case_id,
                    question=case.question,
                    error_type=type(error).__name__,
                    error_message=str(error),
                )
            )

            logger.warning(
                "Agent evaluation failed | case_id=%s error=%s",
                case.case_id,
                error,
            )

    return AgentEvalRun(results=results, failures=failures)


def summarize_agent_results(
    run: AgentEvalRun,
) -> dict[str, float | int | None]:
    total = run.total_cases
    completed = len(run.results)
    failed = len(run.failures)
    passed = sum(r.passed for r in run.results)

    return {
        "total_cases": total,
        "completed_cases": completed,
        "failed_cases": failed,
        "execution_success_rate": (completed / total if total else 0.0),
        "pass_rate": (passed / total if total else 0.0),
        "tool_selection_accuracy": (
            mean(r.selection_correct for r in run.results) if completed else None
        ),
        "tool_sequence_accuracy": (
            mean(r.sequence_correct for r in run.results) if completed else None
        ),
        "failure_count_accuracy": (
            mean(r.failure_count_correct for r in run.results) if completed else None
        ),
        "mean_tool_success_rate": (
            mean(r.tool_success_rate for r in run.results) if completed else None
        ),
        "mean_excess_tool_calls": (
            mean(r.excess_tool_calls for r in run.results) if completed else None
        ),
        "mean_iterations": (
            mean(r.iterations for r in run.results) if completed else None
        ),
        "mean_latency_ms": (
            mean(r.latency_ms for r in run.results) if completed else None
        ),
    }


def save_agent_evaluation_report(
    run: AgentEvalRun,
    output_path: Path,
    max_iterations: int = 5,
    max_tool_calls: int = 10,
) -> None:
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model": os.getenv("OPENAI_MODEL", "gpt-6-luna"),
            "max_iterations": max_iterations,
            "max_tool_calls": max_tool_calls,
            "max_context_chars": MAX_CONTEXT_CHARS,
        },
        "summary": summarize_agent_results(run),
        "results": [asdict(r) for r in run.results],
        "failures": [asdict(f) for f in run.failures],
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    load_dotenv()
    configure_logging()

    max_iterations = 5
    max_tool_calls = 10

    run = evaluate_agent_cases(
        cases=AGENT_EVAL_CASES,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    print("\n=== Agent Evaluation Summary ===")

    print(
        json.dumps(
            summarize_agent_results(run),
            indent=2,
        )
    )

    for result in run.results:
        print(f"\n=== {result.case_id} ===")
        print(f"Passed: {result.passed}")
        print(f"Tools: {result.actual_tools}")
        print(f"Iterations: {result.iterations}")
        print(f"Excess calls: {result.excess_tool_calls}")
        print(f"Latency: {result.latency_ms:.2f} ms")
        print(f"Answer:\n{result.answer}")

    output_path = Path("data/evaluation/agent_eval_day34.json")

    save_agent_evaluation_report(
        run=run,
        output_path=output_path,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    main()
