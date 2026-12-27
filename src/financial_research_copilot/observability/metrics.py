import logging
from dataclasses import dataclass
from typing import Any

from financial_research_copilot.observability.cost import (
    ModelPricing,
    estimate_request_cost,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMRequestMetrics:
    model: str
    operation: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    success: bool
    estimated_cost_usd: float | None = None


def extract_token_usage(
    response: object,
) -> tuple[int | None, int | None, int | None]:
    """Extract input, output, and total token usage."""

    # TODO 1:
    # Retrieve the usage attribute using getattr().
    # Default to None if the attribute is missing.
    usage = getattr(response, "usage", None)  # None

    # TODO 2:
    # If usage is None, return (None, None, None).
    if usage is None:
        return None, None, None

    # TODO 3:
    # Retrieve input_tokens, output_tokens,
    # and total_tokens from usage.
    # Default each missing attribute to None.
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)

    # TODO 4:
    # Return the three values as a tuple.
    return input_tokens, output_tokens, total_tokens


def build_llm_request_metrics(
    model: str,
    operation: str,
    latency_ms: float,
    success: bool,
    response: object | None = None,
    pricing: ModelPricing | None = None,
) -> LLMRequestMetrics:
    """Build telemetry metrics for an LLM request."""

    # TODO 1:
    # Extract input_tokens, output_tokens,
    # and total_tokens from response using
    # extract_token_usage().
    input_token, output_token, total_token = extract_token_usage(response)

    # TODO 2:
    # Calculate estimated_cost_usd using
    # estimate_request_cost().
    estimated_cost_usd = estimate_request_cost(input_token, output_token, pricing)

    # TODO 3:
    # Construct and return an LLMRequestMetrics
    # object containing all eight fields.
    return LLMRequestMetrics(
        model=model,
        operation=operation,
        latency_ms=latency_ms,
        input_tokens=input_token,
        output_tokens=output_token,
        total_tokens=total_token,
        success=success,
        estimated_cost_usd=estimated_cost_usd,
    )


def log_llm_request_metrics(
    metrics: LLMRequestMetrics,
) -> None:
    """Log telemetry for an LLM request."""

    # TODO 1:
    # Format estimated_cost_usd to six decimal places.
    # Use "unknown" if the cost is None.
    cost = metrics.estimated_cost_usd

    cost_display = f"{cost:.6f}" if cost is not None else "unknown"

    # TODO 2:
    # Select the logging level:
    # logging.INFO if metrics.success is True.
    # logging.WARNING otherwise.
    level = logging.INFO if metrics.success else logging.WARNING

    # TODO 3:
    # Use logger.log() with parameterized formatting
    # to log all eight metrics fields.
    logger.log(
        level,
        "LLM request | model=%s operation=%s success=%s latency_ms=%.2f input_tokens=%s output_tokens=%s"
        " total_tokens=%s estimated_cost_usd=%s",
        metrics.model,
        metrics.operation,
        metrics.success,
        metrics.latency_ms,
        metrics.input_tokens,
        metrics.output_tokens,
        metrics.total_tokens,
        cost_display,
    )


def build_llm_span_attributes(
    metrics: LLMRequestMetrics,
) -> dict[str, Any]:
    """Convert LLM request metrics into trace span attributes."""

    return {
        "model": metrics.model,
        "operation": metrics.operation,
        "input_tokens": metrics.input_tokens,
        "output_tokens": metrics.output_tokens,
        "total_tokens": metrics.total_tokens,
        "estimated_cost_usd": metrics.estimated_cost_usd,
    }
