import math

import pytest

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.tools.calculator import (
    calculate_percentage_change,
)


@pytest.mark.parametrize(
    "old_value,new_value,expected",
    [
        (100, 120, 20.0),
        (100, 80, -20.0),
        (100, 100, 0.0),
        (100, 0, -100.0),
        (391, 416, 6.39386189258312),
        (-100, -50, -50.0),
        (-100, 100, -200.0),
        (0.01, 0.02, 100.0),
    ],
)
def test_calculate_percentage_change(
    old_value,
    new_value,
    expected,
):
    result = calculate_percentage_change(
        old_value,
        new_value,
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("old_value", [0.0, -0.0])
def test_reject_zero_denominator(old_value):
    with pytest.raises(InvalidInputError, match="old value is zero"):
        calculate_percentage_change(old_value, 100)


@pytest.mark.parametrize(
    "invalid_value",
    [math.nan, math.inf, -math.inf],
)
@pytest.mark.parametrize("argument", ["old_value", "new_value"])
def test_reject_nonfinite_inputs(invalid_value, argument):
    arguments = {
        "old_value": 100.0,
        "new_value": 120.0,
    }

    arguments[argument] = invalid_value

    with pytest.raises(InvalidInputError, match="not finite"):
        calculate_percentage_change(**arguments)


def test_reject_nonfinite_output():
    with pytest.raises(
        InvalidInputError,
        match="Percentage change is not finite",
    ):
        calculate_percentage_change(1e-308, 1e308)
