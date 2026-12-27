import math

import numpy as np
import pytest

from financial_research_copilot.observability.trace_analytics import (
    calculate_percentile,
)
from financial_research_copilot.observability.trace_analytics import (
    get_http_span,
    get_spans_by_name,
    safe_rate,
)
from dataclasses import FrozenInstanceError, asdict

from financial_research_copilot.observability.trace_analytics import (
    HTTPMetrics,
    LLMMetrics,
    ToolMetrics,
    TraceAnalytics,
    summarize_traces,
)


# ============================================================
# Standard percentile calculations
# ============================================================


@pytest.mark.parametrize(
    "percentile, expected",
    [
        (0, 100),
        (25, 200),
        (50, 300),
        (75, 400),
        (90, 460),
        (95, 480),
        (99, 496),
        (100, 500),
    ],
)
def test_calculate_percentile_standard(percentile, expected):
    values = [100, 200, 300, 400, 500]

    result = calculate_percentile(values, percentile)

    assert result == pytest.approx(expected)


# ============================================================
# Edge cases
# ============================================================


def test_percentile_empty_input():
    assert calculate_percentile([], 95) is None


@pytest.mark.parametrize("percentile", [0, 25, 50, 95, 100])
def test_percentile_single_observation(percentile):
    assert calculate_percentile([250], percentile) == 250


def test_percentile_two_observations():
    result = calculate_percentile([100, 200], 95)

    assert result == pytest.approx(195)


def test_percentile_even_number_of_observations():
    result = calculate_percentile([100, 200, 300, 400], 50)

    assert result == pytest.approx(250)


def test_percentile_unsorted_input():
    result = calculate_percentile([500, 100, 300, 200, 400], 50)

    assert result == pytest.approx(300)


def test_percentile_duplicate_values():
    result = calculate_percentile([100, 100, 200, 200, 300], 50)

    assert result == pytest.approx(200)


def test_percentile_identical_values():
    result = calculate_percentile([100] * 100, 99)

    assert result == pytest.approx(100)


def test_percentile_negative_values():
    result = calculate_percentile([-100, -50, 0, 50, 100], 25)

    assert result == pytest.approx(-50)


def test_percentile_decimal_observations():
    result = calculate_percentile([0.1, 0.2, 0.3, 0.4], 50)

    assert result == pytest.approx(0.25)


def test_percentile_fractional_percentile():
    result = calculate_percentile([0, 100], 99.9)

    assert result == pytest.approx(99.9)


# ============================================================
# Input validation
# ============================================================


@pytest.mark.parametrize(
    "percentile",
    [-1, -0.01, 100.01, 101, math.nan, math.inf, -math.inf],
)
def test_percentile_invalid_percentile(percentile):
    with pytest.raises(ValueError, match="Percentile"):
        calculate_percentile([100, 200, 300], percentile)


@pytest.mark.parametrize(
    "invalid_value",
    [math.nan, math.inf, -math.inf],
)
def test_percentile_non_finite_observations(invalid_value):
    with pytest.raises(ValueError, match="finite"):
        calculate_percentile([100, invalid_value, 300], 50)


def test_percentile_validates_before_empty_input():
    with pytest.raises(ValueError):
        calculate_percentile([], 101)


# ============================================================
# Input immutability
# ============================================================


def test_percentile_does_not_modify_input():
    values = [500, 100, 300, 200, 400]
    original = values.copy()

    calculate_percentile(values, 95)

    assert values == original


# ============================================================
# Reference implementation testing
# ============================================================


@pytest.mark.parametrize(
    "percentile",
    [0, 1, 10, 25, 50, 75, 90, 95, 99, 99.9, 100],
)
def test_percentile_matches_numpy(percentile):
    rng = np.random.default_rng(42)

    values = rng.normal(
        loc=1000,
        scale=250,
        size=1000,
    ).tolist()

    expected = np.percentile(
        values,
        percentile,
        method="linear",
    )

    result = calculate_percentile(values, percentile)

    assert result == pytest.approx(expected)


# ============================================================
# Mathematical properties
# ============================================================


def test_percentile_monotonicity():
    values = [500, 100, 300, 900, 200, 1500]

    results = [
        calculate_percentile(values, p)
        for p in range(101)
    ]

    assert results == sorted(results)


def test_percentile_within_observation_range():
    values = [100, 200, 300, 400, 5000]

    for percentile in range(101):
        result = calculate_percentile(values, percentile)

        assert min(values) <= result <= max(values)


def test_percentile_independent_of_input_order():
    values = [100, 200, 300, 400, 500]
    reversed_values = list(reversed(values))

    assert calculate_percentile(values, 95) == pytest.approx(
        calculate_percentile(reversed_values, 95)
    )


# ============================================================
# Shared fixtures
# ============================================================


@pytest.fixture
def sample_analytics_trace():
    return {
        "schema_version": 1,
        "trace_id": "T1",
        "spans": [
            {
                "span_id": "S1",
                "parent_span_id": "S2",
                "name": "llm_attempt",
                "success": False,
            },
            {
                "span_id": "S3",
                "parent_span_id": "S2",
                "name": "llm_attempt",
                "success": True,
            },
            {
                "span_id": "S2",
                "parent_span_id": "S4",
                "name": "llm_request",
                "success": True,
            },
            {
                "span_id": "S4",
                "parent_span_id": "S5",
                "name": "agent_execution",
                "success": True,
            },
            {
                "span_id": "S5",
                "parent_span_id": None,
                "name": "http_request",
                "success": True,
            },
        ],
    }


# ============================================================
# get_spans_by_name
# ============================================================


def test_get_spans_by_name_multiple_matches(sample_analytics_trace):
    spans = get_spans_by_name(
        sample_analytics_trace,
        "llm_attempt",
    )

    assert len(spans) == 2
    assert all(span["name"] == "llm_attempt" for span in spans)


def test_get_spans_by_name_preserves_order(sample_analytics_trace):
    spans = get_spans_by_name(
        sample_analytics_trace,
        "llm_attempt",
    )

    assert [span["span_id"] for span in spans] == ["S1", "S3"]


def test_get_spans_by_name_single_match(sample_analytics_trace):
    spans = get_spans_by_name(
        sample_analytics_trace,
        "llm_request",
    )

    assert len(spans) == 1
    assert spans[0]["span_id"] == "S2"


def test_get_spans_by_name_no_matches(sample_analytics_trace):
    spans = get_spans_by_name(
        sample_analytics_trace,
        "tool_execution",
    )

    assert spans == []


@pytest.mark.parametrize(
    "trace",
    [
        {},
        {"spans": []},
        {"trace_id": "T1"},
    ],
)
def test_get_spans_by_name_empty_trace(trace):
    assert get_spans_by_name(trace, "llm_request") == []


def test_get_spans_by_name_case_sensitive(sample_analytics_trace):
    assert get_spans_by_name(sample_analytics_trace, "LLM_REQUEST") == []


def test_get_spans_by_name_missing_name():
    trace = {
        "spans": [
            {"span_id": "S1"},
            {"span_id": "S2", "name": "llm_request"},
        ]
    }

    result = get_spans_by_name(trace, "llm_request")

    assert len(result) == 1
    assert result[0]["span_id"] == "S2"


# ============================================================
# get_http_span
# ============================================================


def test_get_http_span_returns_root(sample_analytics_trace):
    span = get_http_span(sample_analytics_trace)

    assert span is not None
    assert span["name"] == "http_request"
    assert span["span_id"] == "S5"
    assert span["parent_span_id"] is None


@pytest.mark.parametrize(
    "trace",
    [
        {},
        {"spans": []},
        {"trace_id": "T1"},
    ],
)
def test_get_http_span_empty_trace(trace):
    assert get_http_span(trace) is None


def test_get_http_span_non_http_root():
    trace = {
        "spans": [
            {
                "name": "agent_execution",
                "parent_span_id": None,
            }
        ]
    }

    assert get_http_span(trace) is None


def test_get_http_span_ignores_nested_http_span():
    trace = {
        "spans": [
            {
                "name": "http_request",
                "parent_span_id": "S1",
            }
        ]
    }

    assert get_http_span(trace) is None


def test_get_http_span_selects_root_over_nested():
    trace = {
        "spans": [
            {
                "name": "http_request",
                "span_id": "nested",
                "parent_span_id": "root",
            },
            {
                "name": "http_request",
                "span_id": "root",
                "parent_span_id": None,
            },
        ]
    }

    result = get_http_span(trace)

    assert result["span_id"] == "root"


def test_get_http_span_returns_first_matching_root():
    trace = {
        "spans": [
            {
                "name": "http_request",
                "span_id": "first",
                "parent_span_id": None,
            },
            {
                "name": "http_request",
                "span_id": "second",
                "parent_span_id": None,
            },
        ]
    }

    result = get_http_span(trace)

    assert result["span_id"] == "first"


# ============================================================
# safe_rate
# ============================================================


@pytest.mark.parametrize(
    "numerator, denominator, expected",
    [
        (0, 10, 0.0),
        (1, 10, 0.1),
        (1, 2, 0.5),
        (3, 4, 0.75),
        (95, 100, 0.95),
        (100, 100, 1.0),
        (1, 3, 1 / 3),
        (2, 3, 2 / 3),
    ],
)
def test_safe_rate(numerator, denominator, expected):
    result = safe_rate(numerator, denominator)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("numerator", [0, 1, 100])
def test_safe_rate_zero_denominator(numerator):
    assert safe_rate(numerator, 0) is None


# ============================================================
# Test data factories
# ============================================================


def make_analytics_span(
    name,
    *,
    success=True,
    duration_ms=100.0,
    parent_span_id=None,
    **attributes,
):
    return {
        "name": name,
        "success": success,
        "duration_ms": duration_ms,
        "parent_span_id": parent_span_id,
        "attributes": attributes,
    }


def make_analytics_trace(*spans):
    return {
        "schema_version": 1,
        "trace_id": "T1",
        "spans": list(spans),
    }


# ============================================================
# Empty analytics
# ============================================================


def test_summarize_empty_traces():
    result = summarize_traces([])

    assert result.total_traces == 0

    assert result.http.total_requests == 0
    assert result.http.successful_requests == 0
    assert result.http.failed_requests == 0
    assert result.http.success_rate is None

    assert result.http.mean_latency_ms is None
    assert result.http.p50_latency_ms is None
    assert result.http.p95_latency_ms is None
    assert result.http.p99_latency_ms is None

    assert result.llm.total_requests == 0
    assert result.llm.total_attempts == 0
    assert result.llm.retry_attempts == 0
    assert result.llm.failed_requests == 0
    assert result.llm.failed_attempts == 0
    assert result.llm.reported_tokens == 0
    assert result.llm.requests_with_usage == 0
    assert result.llm.request_success_rate is None

    assert result.tools.total_calls == 0
    assert result.tools.failed_calls == 0
    assert result.tools.success_rate is None


def test_summarize_trace_without_spans():
    result = summarize_traces([make_analytics_trace()])

    assert result.total_traces == 1
    assert result.http.total_requests == 0
    assert result.llm.total_requests == 0
    assert result.tools.total_calls == 0


# ============================================================
# HTTP analytics
# ============================================================


def test_summarize_successful_http_request():
    trace = make_analytics_trace(
        make_analytics_span(
            "http_request",
            duration_ms=250,
            http_success=True,
        )
    )

    result = summarize_traces([trace])

    assert result.http.total_requests == 1
    assert result.http.successful_requests == 1
    assert result.http.failed_requests == 0
    assert result.http.success_rate == 1.0
    assert result.http.mean_latency_ms == 250
    assert result.http.p95_latency_ms == 250


def test_summarize_failed_http_request():
    trace = make_analytics_trace(
        make_analytics_span(
            "http_request",
            success=True,
            http_success=False,
            http_status_code=502,
        )
    )

    result = summarize_traces([trace])

    assert result.http.total_requests == 1
    assert result.http.successful_requests == 0
    assert result.http.failed_requests == 1
    assert result.http.success_rate == 0.0


def test_summarize_unknown_http_outcome():
    trace = make_analytics_trace(
        make_analytics_span(
            "http_request",
            http_success=None,
        )
    )

    result = summarize_traces([trace])

    assert result.http.total_requests == 1
    assert result.http.successful_requests == 0
    assert result.http.failed_requests == 0
    assert result.http.success_rate is None


def test_summarize_mixed_http_outcomes():
    traces = [
        make_analytics_trace(
            make_analytics_span(
                "http_request",
                http_success=success,
            )
        )
        for success in [True, True, False, None]
    ]

    result = summarize_traces(traces)

    assert result.http.total_requests == 4
    assert result.http.successful_requests == 2
    assert result.http.failed_requests == 1
    assert result.http.success_rate == pytest.approx(2 / 3)


def test_summarize_http_latency_percentiles():
    traces = [
        make_analytics_trace(
            make_analytics_span(
                "http_request",
                duration_ms=duration,
                http_success=True,
            )
        )
        for duration in [100, 200, 300, 400, 500]
    ]

    result = summarize_traces(traces)

    assert result.http.mean_latency_ms == pytest.approx(300)
    assert result.http.p50_latency_ms == pytest.approx(300)
    assert result.http.p95_latency_ms == pytest.approx(480)
    assert result.http.p99_latency_ms == pytest.approx(496)


def test_summarize_missing_http_duration():
    trace = make_analytics_trace(
        make_analytics_span(
            "http_request",
            duration_ms=None,
            http_success=True,
        )
    )

    result = summarize_traces([trace])

    assert result.http.total_requests == 1
    assert result.http.success_rate == 1.0
    assert result.http.mean_latency_ms is None
    assert result.http.p95_latency_ms is None


def test_summarize_ignores_nested_http_span():
    trace = make_analytics_trace(
        make_analytics_span(
            "http_request",
            parent_span_id="parent",
            duration_ms=5000,
            http_success=False,
        ),
        make_analytics_span(
            "http_request",
            duration_ms=100,
            http_success=True,
        ),
    )

    result = summarize_traces([trace])

    assert result.http.total_requests == 1
    assert result.http.mean_latency_ms == 100
    assert result.http.success_rate == 1.0


# ============================================================
# LLM analytics
# ============================================================


def test_summarize_successful_llm_request():
    trace = make_analytics_trace(
        make_analytics_span(
            "llm_attempt",
            attempt_number=1,
        ),
        make_analytics_span(
            "llm_request",
            total_tokens=1200,
        ),
    )

    result = summarize_traces([trace])

    assert result.llm.total_requests == 1
    assert result.llm.total_attempts == 1
    assert result.llm.retry_attempts == 0
    assert result.llm.reported_tokens == 1200
    assert result.llm.requests_with_usage == 1
    assert result.llm.request_success_rate == 1.0


def test_summarize_successful_retry_recovery():
    trace = make_analytics_trace(
        make_analytics_span(
            "llm_attempt",
            success=False,
            attempt_number=1,
        ),
        make_analytics_span(
            "llm_attempt",
            success=False,
            attempt_number=2,
        ),
        make_analytics_span(
            "llm_attempt",
            success=True,
            attempt_number=3,
        ),
        make_analytics_span(
            "llm_request",
            success=True,
            total_tokens=850,
        ),
    )

    result = summarize_traces([trace])

    assert result.llm.total_requests == 1
    assert result.llm.total_attempts == 3
    assert result.llm.retry_attempts == 2
    assert result.llm.failed_attempts == 2
    assert result.llm.failed_requests == 0
    assert result.llm.request_success_rate == 1.0


def test_summarize_retry_exhaustion():
    attempts = [
        make_analytics_span(
            "llm_attempt",
            success=False,
            attempt_number=i,
        )
        for i in range(1, 4)
    ]

    trace = make_analytics_trace(
        *attempts,
        make_analytics_span(
            "llm_request",
            success=False,
        ),
    )

    result = summarize_traces([trace])

    assert result.llm.total_requests == 1
    assert result.llm.failed_requests == 1
    assert result.llm.total_attempts == 3
    assert result.llm.failed_attempts == 3
    assert result.llm.retry_attempts == 2
    assert result.llm.request_success_rate == 0.0


def test_summarize_missing_attempt_number():
    trace = make_analytics_trace(
        make_analytics_span("llm_attempt")
    )

    result = summarize_traces([trace])

    assert result.llm.total_attempts == 1
    assert result.llm.retry_attempts == 0


def test_summarize_attempt_without_request():
    trace = make_analytics_trace(
        make_analytics_span(
            "llm_attempt",
            success=False,
            attempt_number=2,
        )
    )

    result = summarize_traces([trace])

    assert result.llm.total_requests == 0
    assert result.llm.total_attempts == 1
    assert result.llm.failed_attempts == 1
    assert result.llm.retry_attempts == 1
    assert result.llm.request_success_rate is None


# ============================================================
# Token accounting
# ============================================================


def test_summarize_missing_token_usage():
    trace = make_analytics_trace(
        make_analytics_span("llm_request"),
        make_analytics_span(
            "llm_request",
            total_tokens=None,
        ),
    )

    result = summarize_traces([trace])

    assert result.llm.total_requests == 2
    assert result.llm.reported_tokens == 0
    assert result.llm.requests_with_usage == 0


def test_summarize_zero_token_usage():
    trace = make_analytics_trace(
        make_analytics_span(
            "llm_request",
            total_tokens=0,
        )
    )

    result = summarize_traces([trace])

    assert result.llm.reported_tokens == 0
    assert result.llm.requests_with_usage == 1


def test_summarize_mixed_token_usage():
    trace = make_analytics_trace(
        make_analytics_span("llm_request", total_tokens=1200),
        make_analytics_span("llm_request", total_tokens=800),
        make_analytics_span("llm_request", total_tokens=None),
    )

    result = summarize_traces([trace])

    assert result.llm.total_requests == 3
    assert result.llm.reported_tokens == 2000
    assert result.llm.requests_with_usage == 2


def test_summarize_does_not_double_count_tokens():
    trace = make_analytics_trace(
        make_analytics_span("llm_attempt", total_tokens=1000),
        make_analytics_span("llm_request", total_tokens=1000),
        make_analytics_span("agent_execution", total_tokens=1000),
        make_analytics_span("http_request", total_tokens=1000),
    )

    result = summarize_traces([trace])

    assert result.llm.reported_tokens == 1000
    assert result.llm.requests_with_usage == 1


# ============================================================
# Tool analytics
# ============================================================


@pytest.mark.parametrize(
    "outcomes, expected_failures, expected_rate",
    [
        ([True], 0, 1.0),
        ([False], 1, 0.0),
        ([True, False], 1, 0.5),
        ([True, True, False], 1, 2 / 3),
        ([False, False, False], 3, 0.0),
    ],
)
def test_summarize_tool_metrics(
    outcomes,
    expected_failures,
    expected_rate,
):
    trace = make_analytics_trace(
        *(
            make_analytics_span(
                "tool_execution",
                success=success,
            )
            for success in outcomes
        )
    )

    result = summarize_traces([trace])

    assert result.tools.total_calls == len(outcomes)
    assert result.tools.failed_calls == expected_failures
    assert result.tools.success_rate == pytest.approx(expected_rate)


# ============================================================
# Combined analytics
# ============================================================


def test_summarize_multiple_trace_types():
    traces = [
        make_analytics_trace(
            make_analytics_span("http_request", http_success=True),
            make_analytics_span("llm_request", total_tokens=1000),
            make_analytics_span("tool_execution"),
        ),
        make_analytics_trace(
            make_analytics_span("llm_request", total_tokens=500),
            make_analytics_span("tool_execution", success=False),
        ),
        make_analytics_trace(
            make_analytics_span("http_request", http_success=False),
            make_analytics_span("llm_request", success=False),
        ),
    ]

    result = summarize_traces(traces)

    assert result.total_traces == 3

    assert result.http.total_requests == 2
    assert result.http.success_rate == 0.5

    assert result.llm.total_requests == 3
    assert result.llm.failed_requests == 1
    assert result.llm.reported_tokens == 1500
    assert result.llm.request_success_rate == pytest.approx(2 / 3)

    assert result.tools.total_calls == 2
    assert result.tools.success_rate == 0.5


def test_summarize_ignores_unrelated_spans():
    trace = make_analytics_trace(
        make_analytics_span("agent_execution"),
        make_analytics_span("agent_iteration"),
        make_analytics_span("unknown_operation"),
    )

    result = summarize_traces([trace])

    assert result.total_traces == 1
    assert result.http.total_requests == 0
    assert result.llm.total_requests == 0
    assert result.tools.total_calls == 0


# ============================================================
# Iterable and generator support
# ============================================================


def test_summarize_accepts_generator():
    traces = (
        make_analytics_trace(
            make_analytics_span(
                "http_request",
                duration_ms=i,
                http_success=True,
            )
        )
        for i in range(1, 101)
    )

    result = summarize_traces(traces)

    assert result.total_traces == 100
    assert result.http.total_requests == 100
    assert result.http.mean_latency_ms == pytest.approx(50.5)


def test_summarize_only_iterates_once():
    class SinglePassIterable:
        def __init__(self):
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1

            if self.iterations > 1:
                raise AssertionError("Iterable consumed more than once")

            yield make_analytics_trace(
                make_analytics_span("http_request", http_success=True),
                make_analytics_span("llm_request", total_tokens=500),
                make_analytics_span("tool_execution"),
            )

    traces = SinglePassIterable()

    result = summarize_traces(traces)

    assert traces.iterations == 1
    assert result.total_traces == 1
    assert result.http.total_requests == 1
    assert result.llm.total_requests == 1
    assert result.tools.total_calls == 1


# ============================================================
# Dataclass validation
# ============================================================


def test_summarize_returns_expected_dataclasses():
    result = summarize_traces([])

    assert isinstance(result, TraceAnalytics)
    assert isinstance(result.http, HTTPMetrics)
    assert isinstance(result.llm, LLMMetrics)
    assert isinstance(result.tools, ToolMetrics)


def test_analytics_dataclass_is_frozen():
    result = summarize_traces([])

    with pytest.raises(FrozenInstanceError):
        result.total_traces = 100


def test_analytics_supports_dictionary_conversion():
    result = summarize_traces([])

    data = asdict(result)

    assert data["total_traces"] == 0
    assert data["http"]["success_rate"] is None
    assert data["llm"]["reported_tokens"] == 0
    assert data["tools"]["total_calls"] == 0
