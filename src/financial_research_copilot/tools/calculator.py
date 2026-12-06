import math

from financial_research_copilot.exceptions import InvalidInputError


def calculate_percentage_change(
    old_value: float,
    new_value: float,
) -> float:
    """Calculate the percentage change between two values."""

    if not math.isfinite(old_value) or not math.isfinite(new_value):
        raise InvalidInputError("one of the values is not finite")

    if old_value == 0:
        raise InvalidInputError("old value is zero")

    result = (new_value - old_value) / old_value * 100

    if not math.isfinite(result):
        raise InvalidInputError("Percentage change is not finite")

    return result
