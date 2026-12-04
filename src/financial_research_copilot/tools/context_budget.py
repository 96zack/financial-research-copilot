from typing import Any

from financial_research_copilot.exceptions import InvalidInputError


def apply_context_budget(
    results: list[dict[str, Any]],
    max_chars: int = 4000,
) -> list[dict[str, Any]]:
    """Select ranked search results within a character budget."""
    if max_chars <= 0:
        raise InvalidInputError("Max characters can not be negative")

    after_budget_result = []
    current_length = 0
    for r in results:
        remaining_chars = max_chars - current_length

        if remaining_chars <= 0:
            break

        temp_r = r.copy()
        temp_r["text"] = r["text"][:remaining_chars]

        current_length += len(temp_r["text"])
        after_budget_result.append(temp_r)

    return after_budget_result
