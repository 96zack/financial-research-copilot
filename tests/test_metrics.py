from types import SimpleNamespace

import pytest

from financial_research_copilot.observability.cost import ModelPricing
from financial_research_copilot.observability.metrics import (
    LLMRequestMetrics,
    build_llm_request_metrics,
    build_llm_span_attributes,
    extract_token_usage,
)


@pytest.fixture
def sample_llm_metrics():
    return LLMRequestMetrics(
        model="test-model",
        operation="text_generation",
        latency_ms=1250.0,
        success=True,
        input_tokens=1000,
        output_tokens=200,
        total_tokens=1200,
        estimated_cost_usd=0.0025,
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


def test_build_llm_span_attributes(sample_llm_metrics):
    result = build_llm_span_attributes(sample_llm_metrics)

    assert result == {
        "model": "test-model",
        "operation": "text_generation",
        "input_tokens": 1000,
        "output_tokens": 200,
        "total_tokens": 1200,
        "estimated_cost_usd": 0.0025,
    }


def test_llm_span_attributes_exclude_redundant_fields(
    sample_llm_metrics,
):
    result = build_llm_span_attributes(sample_llm_metrics)

    assert "latency_ms" not in result
    assert "success" not in result


def test_llm_span_attributes_preserve_missing_values():
    metrics = LLMRequestMetrics(
        model="test-model",
        operation="text_generation",
        latency_ms=500.0,
        success=False,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        estimated_cost_usd=None,
    )

    result = build_llm_span_attributes(metrics)

    assert result["input_tokens"] is None
    assert result["output_tokens"] is None
    assert result["total_tokens"] is None
    assert result["estimated_cost_usd"] is None


def test_llm_span_attributes_preserve_zero_values():
    metrics = LLMRequestMetrics(
        model="test-model",
        operation="text_generation",
        latency_ms=500.0,
        success=True,
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        estimated_cost_usd=0.0,
    )

    result = build_llm_span_attributes(metrics)

    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["total_tokens"] == 0
    assert result["estimated_cost_usd"] == 0.0


def test_llm_span_attributes_preserve_numeric_types(
    sample_llm_metrics,
):
    result = build_llm_span_attributes(sample_llm_metrics)

    assert isinstance(result["input_tokens"], int)
    assert isinstance(result["output_tokens"], int)
    assert isinstance(result["total_tokens"], int)
    assert isinstance(result["estimated_cost_usd"], float)


def test_llm_span_attributes_return_independent_dicts(
    sample_llm_metrics,
):
    first = build_llm_span_attributes(sample_llm_metrics)
    second = build_llm_span_attributes(sample_llm_metrics)

    first["model"] = "modified"

    assert first is not second
    assert second["model"] == "test-model"
    assert sample_llm_metrics.model == "test-model"


def test_llm_span_attributes_allowed_fields(sample_llm_metrics):
    result = build_llm_span_attributes(sample_llm_metrics)

    assert set(result) == {
        "model",
        "operation",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "estimated_cost_usd",
    }
