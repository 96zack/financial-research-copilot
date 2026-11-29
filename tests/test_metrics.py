from types import SimpleNamespace

import pytest

from financial_research_copilot.observability.cost import ModelPricing
from financial_research_copilot.observability.metrics import (
    build_llm_request_metrics,
    extract_token_usage,
)


def test_extract_token_usage_complete():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
    )

    assert extract_token_usage(response) == (100, 50, 150)


def test_extract_token_usage_none():
    response = SimpleNamespace(usage=None)

    assert extract_token_usage(response) == (None, None, None)


def test_extract_token_usage_missing_attribute():
    response = SimpleNamespace()

    assert extract_token_usage(response) == (None, None, None)


def test_extract_token_usage_partial():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=100,
        )
    )

    assert extract_token_usage(response) == (100, None, None)


def test_extract_token_usage_zero():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )
    )

    assert extract_token_usage(response) == (0, 0, 0)


def test_build_llm_request_metrics_success():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=2400,
            output_tokens=400,
            total_tokens=2800,
        )
    )

    metrics = build_llm_request_metrics(
        model="example-model",
        operation="structured_generation",
        latency_ms=1850.0,
        success=True,
        response=response,
        pricing=ModelPricing(2.0, 8.0),
    )

    assert metrics.model == "example-model"
    assert metrics.operation == "structured_generation"
    assert metrics.latency_ms == 1850.0
    assert metrics.success is True
    assert metrics.input_tokens == 2400
    assert metrics.output_tokens == 400
    assert metrics.total_tokens == 2800
    assert metrics.estimated_cost_usd == pytest.approx(0.008)


def test_build_llm_request_metrics_failure():
    metrics = build_llm_request_metrics(
        model="example-model",
        operation="structured_generation",
        latency_ms=3200.0,
        success=False,
    )

    assert metrics.success is False
    assert metrics.latency_ms == 3200.0
    assert metrics.input_tokens is None
    assert metrics.output_tokens is None
    assert metrics.total_tokens is None
    assert metrics.estimated_cost_usd is None


def test_build_llm_request_metrics_missing_pricing():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
    )

    metrics = build_llm_request_metrics(
        model="example-model",
        operation="grounding_evaluation",
        latency_ms=1000.0,
        success=True,
        response=response,
    )

    assert metrics.success is True
    assert metrics.input_tokens == 100
    assert metrics.output_tokens == 50
    assert metrics.total_tokens == 150
    assert metrics.estimated_cost_usd is None


def test_build_llm_request_metrics_missing_usage():
    metrics = build_llm_request_metrics(
        model="example-model",
        operation="structured_generation",
        latency_ms=1500.0,
        success=True,
        response=SimpleNamespace(),
        pricing=ModelPricing(2.0, 8.0),
    )

    assert metrics.success is True
    assert metrics.input_tokens is None
    assert metrics.output_tokens is None
    assert metrics.total_tokens is None
    assert metrics.estimated_cost_usd is None
