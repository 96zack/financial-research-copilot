import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    input_cost_per_million: float
    output_cost_per_million: float


def estimate_request_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    pricing: ModelPricing | None,
) -> float | None:
    """Estimate the cost of an LLM request in USD."""

    # TODO 1:
    # If input_tokens, output_tokens, or pricing
    # is None, return None.
    if input_tokens is None or output_tokens is None or pricing is None:
        return None

    # TODO 2:
    # Raise ValueError if either token count
    # is negative.
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("input or output token can not be negative")

    # TODO 3:
    # Raise ValueError if either pricing rate
    # is negative.
    if pricing.input_cost_per_million < 0 or pricing.output_cost_per_million < 0:
        raise ValueError("pricing rate can not be negative")

    # TODO 4:
    # Calculate input cost.
    input_cost = input_tokens * pricing.input_cost_per_million / 1e6

    # TODO 5:
    # Calculate output cost.
    output_cost = output_tokens * pricing.output_cost_per_million / 1e6

    # TODO 6:
    # Return the combined cost.
    return input_cost + output_cost


def load_model_pricing() -> ModelPricing | None:
    """Load model pricing from environment variables."""

    raw_input = os.getenv("OPENAI_INPUT_COST_PER_MILLION")
    raw_output = os.getenv("OPENAI_OUTPUT_COST_PER_MILLION")

    if not raw_input or not raw_output:
        return None

    input_price = float(raw_input)
    output_price = float(raw_output)

    if not math.isfinite(input_price) or input_price < 0:
        raise ValueError("input rate can not be negative or non-finite")

    if not math.isfinite(output_price) or output_price < 0:
        raise ValueError("output rate can not be negative or non-finite")

    return ModelPricing(
        input_cost_per_million=input_price,
        output_cost_per_million=output_price,
    )
