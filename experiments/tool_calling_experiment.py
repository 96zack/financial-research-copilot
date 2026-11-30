from dotenv import load_dotenv

from financial_research_copilot.generation.llm_client import (
    generate_tool_response,
)
from financial_research_copilot.observability.logging_config import (
    configure_logging,
)
from financial_research_copilot.tools.tool_call import (
    extract_tool_calls,
)


def main() -> None:
    load_dotenv()
    configure_logging("INFO")

    questions = [
        "Calculate the percentage change in revenue from 391 to 416 billion.",
        "What is gross margin?",
        "Revenue increased from 100 to 120, while operating expenses "
        "decreased from 80 to 72. Calculate both percentage changes.",
    ]

    for question in questions:
        print(f"\nQuestion: {question}")

        response = generate_tool_response(question)
        tool_calls = extract_tool_calls(response)

        print(f"Response ID: {response.id}")
        print(f"Output types: {[item.type for item in response.output]}")
        print(f"Output text: {response.output_text}")
        print(f"Number of tool calls: {len(tool_calls)}")

        for call in tool_calls:
            print(f"  Call ID: {call.call_id}")
            print(f"  Tool: {call.name}")
            print(f"  Arguments: {call.arguments}")


if __name__ == "__main__":
    main()
