import json
import time
from dataclasses import asdict

from dotenv import load_dotenv

from financial_research_copilot.agents.financial_agent import (
    run_agent,
)
from financial_research_copilot.exceptions import CopilotError
from financial_research_copilot.observability.logging_config import (
    configure_logging,
)

QUESTIONS = [
    (
        "direct_answer",
        "What is the difference between gross margin and operating margin?",
    ),
    (
        "calculator",
        "Calculate the percentage change from 391 to 416.",
    ),
    (
        "filing_search",
        "According to Apple's indexed 10-K, what drove "
        "the change in gross margin in 2026?",
    ),
    (
        "multiple_tools",
        "Retrieve Apple's latest 10-K metadata using "
        "CIK 320193 and summarize the supply chain risks "
        "from the locally indexed filing.",
    ),
    (
        "dependent_tools",
        "Use search_filings to find Apple's total gross "
        "margin percentages for 2025 and 2026. Then use "
        "the calculator to compute the relative percentage "
        "change. Explain the difference between the "
        "relative change and the percentage-point change.",
    ),
    (
        "tool_failure",
        "Use the calculator to calculate the percentage change from 0 to 100.",
    ),
]


def main():
    load_dotenv()
    configure_logging()

    for case_id, question in QUESTIONS:
        print("\n" + "=" * 80)
        print(f"CASE: {case_id}")
        print(f"QUESTION: {question}")

        start = time.perf_counter()

        try:
            result = run_agent(
                question,
                max_iterations=5,
                max_tool_calls=10,
            )

            elapsed = time.perf_counter() - start

            print(f"\nANSWER:\n{result.answer}")
            print(f"\nITERATIONS: {result.iterations}")
            print(f"TOOL CALLS: {len(result.tool_results)}")
            print(f"LATENCY: {elapsed:.2f}s")
            print(f"RESPONSE ID: {result.response_id}")

            for tool_result in result.tool_results:
                print(
                    json.dumps(
                        asdict(tool_result),
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )

        except CopilotError as error:
            print(f"ERROR: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
