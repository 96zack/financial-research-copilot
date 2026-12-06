import json
from dataclasses import asdict

from dotenv import load_dotenv

from financial_research_copilot.generation.llm_client import (
    generate_tool_response,
)
from financial_research_copilot.observability.logging_config import (
    configure_logging,
)
from financial_research_copilot.tools.executor import (
    execute_tool_calls,
)
from financial_research_copilot.tools.tool_call import (
    extract_tool_calls,
)


def main():
    load_dotenv()
    configure_logging("INFO")

    questions = [
        "Revenue increased from 391 billion to 416 billion. "
        "What was the percentage change?",
        "What factors affect Apple's gross margin according to its indexed 10-K?",
        "When did Apple, CIK 320193, file its latest 10-K?",
        "Find Apple's latest 10-K filing date using CIK 320193 "
        "and search its indexed filing for supply chain risks.",
        "What is gross margin?",
    ]

    for question in questions:
        print("\n" + "=" * 80)
        print(f"Question: {question}")

        response = generate_tool_response(question)
        calls = extract_tool_calls(response)

        print(f"Tool calls: {len(calls)}")

        for call in calls:
            print(f"\nTool: {call.name}")
            print(f"Arguments: {call.arguments}")

        results = execute_tool_calls(calls)

        for result in results:
            print("\nExecution result:")
            print(
                json.dumps(
                    asdict(result),
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )

        if not calls:
            print(f"Direct answer: {response.output_text}")


if __name__ == "__main__":
    main()
