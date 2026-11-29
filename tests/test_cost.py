import pytest

from financial_research_copilot.observability.cost import (
    ModelPricing,
    estimate_request_cost,
    load_model_pricing,
)


@pytest.fixture
def pricing() -> ModelPricing:
    return ModelPricing(
        input_cost_per_million=2.0,
        output_cost_per_million=8.0,
    )


@pytest.mark.parametrize(
    "input_tokens, output_tokens",
    [
        (None, 500),
        (1000, None),
        (None, None),
    ],
)
def test_estimate_request_cost_missing_tokens(input_tokens, output_tokens, pricing):
    result = estimate_request_cost(input_tokens, output_tokens, pricing)

    assert result is None


def test_estimate_request_cost_missing_pricing():
    result = estimate_request_cost(
        input_tokens=1000,
        output_tokens=500,
        pricing=None,
    )

    assert result is None


@pytest.mark.parametrize(
    "input_tokens, output_tokens",
    [
        (-100, 500),
        (1000, -500),
        (-100, -500),
    ],
)
def test_estimate_request_cost_negative_tokens(input_tokens, output_tokens, pricing):
    with pytest.raises(
        ValueError,
        match="input or output token can not be negative",
    ):
        estimate_request_cost(input_tokens, output_tokens, pricing)


@pytest.mark.parametrize(
    "input_rate, output_rate",
    [
        (-2.0, 8.0),
        (2.0, -8.0),
        (-2.0, -8.0),
    ],
)
def test_estimate_request_cost_negative_pricing(input_rate, output_rate):
    pricing = ModelPricing(
        input_cost_per_million=input_rate,
        output_cost_per_million=output_rate,
    )

    with pytest.raises(
        ValueError,
        match="pricing rate can not be negative",
    ):
        estimate_request_cost(1000, 500, pricing)


def test_load_model_pricing_valid(monkeypatch):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", "2.0")
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", "8.0")

    assert load_model_pricing() == ModelPricing(2.0, 8.0)


@pytest.mark.parametrize(
    "missing_variable",
    [
        "OPENAI_INPUT_COST_PER_MILLION",
        "OPENAI_OUTPUT_COST_PER_MILLION",
    ],
)
def test_load_model_pricing_missing(monkeypatch, missing_variable):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", "2.0")
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", "8.0")

    monkeypatch.delenv(missing_variable, raising=False)

    assert load_model_pricing() is None


@pytest.mark.parametrize(
    "input_rate, output_rate",
    [
        ("", "8.0"),
        ("2.0", ""),
        ("", ""),
    ],
)
def test_load_model_pricing_empty(monkeypatch, input_rate, output_rate):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", input_rate)
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", output_rate)

    assert load_model_pricing() is None


def test_load_model_pricing_zero(monkeypatch):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", "0")
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", "0")

    assert load_model_pricing() == ModelPricing(0.0, 0.0)


@pytest.mark.parametrize(
    "input_rate, output_rate",
    [
        ("abc", "8.0"),
        ("2.0", "abc"),
        ("-2.0", "8.0"),
        ("2.0", "-8.0"),
        ("nan", "8.0"),
        ("2.0", "nan"),
        ("inf", "8.0"),
        ("2.0", "inf"),
        ("-inf", "8.0"),
        ("2.0", "-inf"),
    ],
)
def test_load_model_pricing_invalid(monkeypatch, input_rate, output_rate):
    monkeypatch.setenv("OPENAI_INPUT_COST_PER_MILLION", input_rate)
    monkeypatch.setenv("OPENAI_OUTPUT_COST_PER_MILLION", output_rate)

    with pytest.raises(ValueError):
        load_model_pricing()
