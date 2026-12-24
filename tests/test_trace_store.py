import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from financial_research_copilot.observability import trace_store
from financial_research_copilot.observability.trace_store import (
    DEFAULT_TRACE_STORE_PATH,
    TRACE_SCHEMA_VERSION,
    get_trace_store_path,
    iter_traces,
    save_trace,
    serialize_span,
    serialize_trace,
    try_save_trace,
)
from financial_research_copilot.observability.tracing import (
    Span,
    Trace,
)


@pytest.fixture
def sample_span():
    return Span(
        trace_id="T1",
        span_id="S1",
        parent_span_id=None,
        name="llm_request",
        started_at=datetime(
            2026,
            12,
            24,
            12,
            30,
            0,
            tzinfo=timezone.utc,
        ),
        duration_ms=1250.5,
        success=True,
        error_type=None,
        attributes={
            "model": "test-model",
            "total_tokens": 1200,
        },
    )


@pytest.fixture
def sample_trace(sample_span):
    return Trace(
        trace_id="T1",
        spans=[sample_span],
    )


def test_serialize_span(sample_span):
    result = serialize_span(sample_span)

    assert result == {
        "trace_id": "T1",
        "span_id": "S1",
        "parent_span_id": None,
        "name": "llm_request",
        "started_at": "2026-12-24T12:30:00+00:00",
        "duration_ms": 1250.5,
        "success": True,
        "error_type": None,
        "attributes": {
            "model": "test-model",
            "total_tokens": 1200,
        },
    }


def test_serialize_span_timestamp(sample_span):
    result = serialize_span(sample_span)

    assert isinstance(result["started_at"], str)
    assert result["started_at"] == sample_span.started_at.isoformat()


def test_serialize_span_preserves_types(sample_span):
    result = serialize_span(sample_span)

    assert isinstance(result["duration_ms"], float)
    assert isinstance(result["success"], bool)
    assert isinstance(result["attributes"], dict)
    assert isinstance(result["attributes"]["total_tokens"], int)


def test_serialize_span_preserves_none(sample_span):
    result = serialize_span(sample_span)

    assert result["parent_span_id"] is None
    assert result["error_type"] is None


def test_serialize_span_does_not_mutate_original(sample_span):
    result = serialize_span(sample_span)

    result["attributes"]["model"] = "modified"
    result["duration_ms"] = 9999.0

    assert sample_span.attributes["model"] == "test-model"
    assert sample_span.duration_ms == 1250.5
    assert isinstance(sample_span.started_at, datetime)


def test_serialize_failed_span():
    span = Span(
        trace_id="T1",
        span_id="S2",
        parent_span_id="S1",
        name="tool_execution",
        started_at=datetime.now(timezone.utc),
        duration_ms=20.5,
        success=False,
        error_type="InvalidInputError",
    )

    result = serialize_span(span)

    assert result["success"] is False
    assert result["error_type"] == "InvalidInputError"
    assert result["parent_span_id"] == "S1"


def test_serialize_trace(sample_trace):
    result = serialize_trace(sample_trace)

    assert result["schema_version"] == TRACE_SCHEMA_VERSION
    assert result["trace_id"] == "T1"
    assert len(result["spans"]) == 1

    assert result["spans"][0] == serialize_span(sample_trace.spans[0])


def test_serialize_empty_trace():
    trace = Trace(trace_id="T1")

    result = serialize_trace(trace)

    assert result == {
        "schema_version": TRACE_SCHEMA_VERSION,
        "trace_id": "T1",
        "spans": [],
    }


def test_serialize_trace_preserves_span_order(sample_span):
    child = Span(
        trace_id="T1",
        span_id="S2",
        parent_span_id="S1",
        name="llm_attempt",
        started_at=sample_span.started_at,
        duration_ms=100.0,
        success=True,
    )

    trace = Trace(
        trace_id="T1",
        spans=[child, sample_span],
    )

    result = serialize_trace(trace)

    assert [span["span_id"] for span in result["spans"]] == ["S2", "S1"]


def test_serialize_trace_does_not_mutate_original(sample_trace):
    result = serialize_trace(sample_trace)

    result["spans"].clear()

    assert len(sample_trace.spans) == 1


def test_serialize_trace_schema_version(sample_trace):
    result = serialize_trace(sample_trace)

    assert result["schema_version"] == 1
    assert isinstance(result["schema_version"], int)


def test_serialized_span_json_round_trip(sample_span):
    original = serialize_span(sample_span)

    encoded = json.dumps(original, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded == original


def test_serialized_trace_json_round_trip(sample_trace):
    original = serialize_trace(sample_trace)

    encoded = json.dumps(original, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded == original


def test_timestamp_round_trip(sample_span):
    result = serialize_span(sample_span)

    restored = datetime.fromisoformat(result["started_at"])

    assert restored == sample_span.started_at
    assert restored.tzinfo == timezone.utc


def test_save_trace_creates_file(tmp_path, sample_trace):
    path = tmp_path / "traces.jsonl"

    save_trace(sample_trace, path)

    assert path.is_file()


def test_save_trace_creates_parent_directories(tmp_path, sample_trace):
    path = tmp_path / "data" / "traces" / "records.jsonl"

    save_trace(sample_trace, path)

    assert path.parent.is_dir()
    assert path.is_file()


def test_save_trace_writes_correct_record(tmp_path, sample_trace):
    path = tmp_path / "traces.jsonl"

    save_trace(sample_trace, path)

    record = json.loads(path.read_text(encoding="utf-8"))

    assert record == serialize_trace(sample_trace)


def test_save_trace_ends_with_newline(tmp_path, sample_trace):
    path = tmp_path / "traces.jsonl"

    save_trace(sample_trace, path)

    content = path.read_text(encoding="utf-8")

    assert content.endswith("\n")
    assert content.count("\n") == 1


def test_save_empty_trace(tmp_path):
    path = tmp_path / "traces.jsonl"

    trace = Trace(trace_id="empty")

    save_trace(trace, path)

    record = json.loads(path.read_text(encoding="utf-8"))

    assert record["trace_id"] == "empty"
    assert record["spans"] == []


def test_save_trace_appends_records(tmp_path):
    path = tmp_path / "traces.jsonl"

    save_trace(Trace(trace_id="T1"), path)
    save_trace(Trace(trace_id="T2"), path)
    save_trace(Trace(trace_id="T3"), path)

    lines = path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 3

    records = [json.loads(line) for line in lines]

    assert [record["trace_id"] for record in records] == ["T1", "T2", "T3"]


def test_save_trace_preserves_existing_content(tmp_path, sample_trace):
    path = tmp_path / "traces.jsonl"

    existing = '{"trace_id":"existing"}\n'

    path.write_text(existing, encoding="utf-8")

    save_trace(sample_trace, path)

    content = path.read_text(encoding="utf-8")

    assert content.startswith(existing)
    assert len(content.splitlines()) == 2


def test_save_trace_preserves_unicode(tmp_path, sample_span):
    path = tmp_path / "traces.jsonl"

    span = replace(
        sample_span,
        attributes={"description": "苹果公司财务分析"},
    )

    trace = Trace(trace_id="T1", spans=[span])

    save_trace(trace, path)

    content = path.read_text(encoding="utf-8")

    assert "苹果公司财务分析" in content

    record = json.loads(content)

    assert record["spans"][0]["attributes"]["description"] == "苹果公司财务分析"


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_save_trace_rejects_non_finite_values(
    tmp_path,
    sample_span,
    invalid_value,
):
    path = tmp_path / "traces.jsonl"

    span = replace(
        sample_span,
        duration_ms=invalid_value,
    )

    trace = Trace(trace_id="T1", spans=[span])

    with pytest.raises(ValueError):
        save_trace(trace, path)

    assert not path.exists()


def test_serialization_failure_preserves_existing_records(
    tmp_path,
    sample_span,
):
    path = tmp_path / "traces.jsonl"

    save_trace(Trace(trace_id="valid"), path)

    original = path.read_bytes()

    invalid_span = replace(
        sample_span,
        attributes={"invalid": float("nan")},
    )

    invalid_trace = Trace(
        trace_id="T1",
        spans=[invalid_span],
    )

    with pytest.raises(ValueError):
        save_trace(invalid_trace, path)

    assert path.read_bytes() == original


def test_save_trace_propagates_filesystem_error(
    tmp_path,
    sample_trace,
):
    directory = tmp_path / "directory"
    directory.mkdir()

    with pytest.raises(OSError):
        save_trace(sample_trace, directory)


def test_concurrent_trace_writes(tmp_path):
    path = tmp_path / "traces.jsonl"

    traces = [Trace(trace_id=f"T{i}") for i in range(100)]

    def write_trace(trace):
        save_trace(trace, path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_trace, traces))

    lines = path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 100

    records = [json.loads(line) for line in lines]

    actual_ids = {record["trace_id"] for record in records}

    expected_ids = {f"T{i}" for i in range(100)}

    assert actual_ids == expected_ids


def test_iter_traces_reads_saved_trace(tmp_path, sample_trace):
    path = tmp_path / "traces.jsonl"

    save_trace(sample_trace, path)

    records = list(iter_traces(path))

    assert records == [serialize_trace(sample_trace)]


def test_iter_traces_preserves_order(tmp_path):
    path = tmp_path / "traces.jsonl"

    for i in range(5):
        save_trace(Trace(trace_id=f"T{i}"), path)

    records = list(iter_traces(path))

    assert [record["trace_id"] for record in records] == ["T0", "T1", "T2", "T3", "T4"]


def test_iter_traces_empty_file(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.touch()

    assert list(iter_traces(path)) == []


def test_iter_traces_skips_blank_lines(tmp_path):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        '\n{"trace_id":"T1"}\n   \n\t\n{"trace_id":"T2"}\n',
        encoding="utf-8",
    )

    records = list(iter_traces(path, strict=True))

    assert records == [
        {"trace_id": "T1"},
        {"trace_id": "T2"},
    ]


def test_iter_traces_skips_malformed_json(tmp_path, caplog):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        '{"trace_id":"T1"}\ninvalid-json\n{"trace_id":"T2"}\n',
        encoding="utf-8",
    )

    records = list(iter_traces(path))

    assert len(records) == 2
    assert records[0]["trace_id"] == "T1"
    assert records[1]["trace_id"] == "T2"

    assert "line=2" in caplog.text
    assert "JSONDecodeError" in caplog.text


@pytest.mark.parametrize(
    "invalid_record",
    [
        "[]",
        "123",
        "null",
        '"text"',
        "true",
    ],
)
def test_iter_traces_skips_non_dictionary_records(
    tmp_path,
    invalid_record,
):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        invalid_record + "\n",
        encoding="utf-8",
    )

    assert list(iter_traces(path)) == []


def test_iter_traces_skips_truncated_final_record(tmp_path):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        '{"trace_id":"T1"}\n{"trace_id":"T2"',
        encoding="utf-8",
    )

    records = list(iter_traces(path))

    assert records == [{"trace_id": "T1"}]


def test_iter_traces_does_not_log_raw_record(tmp_path, caplog):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        "invalid-json-confidential-test-content\n",
        encoding="utf-8",
    )

    list(iter_traces(path))

    assert "Skipping invalid trace record" in caplog.text
    assert "confidential-test-content" not in caplog.text


def test_iter_traces_strict_raises_on_invalid_json(tmp_path):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        '{"trace_id":"T1"}\ninvalid-json\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        list(iter_traces(path, strict=True))


def test_iter_traces_strict_preserves_original_exception(tmp_path):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        "invalid-json\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        list(iter_traces(path, strict=True))

    assert isinstance(
        exc_info.value.__cause__,
        json.JSONDecodeError,
    )


def test_iter_traces_strict_rejects_non_dictionary(tmp_path):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        "[1, 2, 3]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1"):
        list(iter_traces(path, strict=True))


def test_iter_traces_is_lazy(tmp_path):
    path = tmp_path / "missing.jsonl"

    records = iter_traces(path)

    with pytest.raises(FileNotFoundError):
        next(records)


def test_iter_traces_yields_before_encountering_error(tmp_path):
    path = tmp_path / "traces.jsonl"

    path.write_text(
        '{"trace_id":"T1"}\ninvalid-json\n',
        encoding="utf-8",
    )

    records = iter_traces(path, strict=True)

    assert next(records) == {"trace_id": "T1"}

    with pytest.raises(ValueError, match="line 2"):
        next(records)


def test_iter_traces_generator_exhaustion(tmp_path):
    path = tmp_path / "traces.jsonl"

    save_trace(Trace(trace_id="T1"), path)

    records = iter_traces(path)

    assert next(records)["trace_id"] == "T1"

    with pytest.raises(StopIteration):
        next(records)


def test_trace_store_path_missing_environment(monkeypatch):
    monkeypatch.delenv("TRACE_STORE_PATH", raising=False)

    result = get_trace_store_path()

    assert result == DEFAULT_TRACE_STORE_PATH
    assert isinstance(result, Path)


@pytest.mark.parametrize(
    "value",
    ["", " ", "   ", "\t", "\n", " \t\n "],
)
def test_trace_store_path_blank_environment(monkeypatch, value):
    monkeypatch.setenv("TRACE_STORE_PATH", value)

    assert get_trace_store_path() == DEFAULT_TRACE_STORE_PATH


def test_trace_store_path_custom_environment(monkeypatch, tmp_path):
    path = tmp_path / "custom" / "traces.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(path))

    assert get_trace_store_path() == path


def test_trace_store_path_strips_whitespace(monkeypatch):
    monkeypatch.setenv(
        "TRACE_STORE_PATH",
        "  /resources/traces/traces.jsonl  ",
    )

    assert get_trace_store_path() == Path("/resources/traces/traces.jsonl")


def test_trace_store_path_relative_path(monkeypatch):
    monkeypatch.setenv(
        "TRACE_STORE_PATH",
        "custom/traces.jsonl",
    )

    assert get_trace_store_path() == Path("custom/traces.jsonl")


def test_trace_store_path_reflects_environment_changes(monkeypatch):
    monkeypatch.setenv("TRACE_STORE_PATH", "/tmp/first.jsonl")

    first = get_trace_store_path()

    monkeypatch.setenv("TRACE_STORE_PATH", "/tmp/second.jsonl")

    second = get_trace_store_path()

    assert first == Path("/tmp/first.jsonl")
    assert second == Path("/tmp/second.jsonl")
    assert first != second


def test_get_trace_store_path_has_no_filesystem_side_effects(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "nonexistent" / "traces.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(path))

    result = get_trace_store_path()

    assert result == path
    assert not path.exists()
    assert not path.parent.exists()


def test_try_save_trace_success(tmp_path, sample_trace):
    path = tmp_path / "traces.jsonl"

    result = try_save_trace(sample_trace, path)

    assert result is True
    assert path.is_file()

    records = list(iter_traces(path))
    assert records == [serialize_trace(sample_trace)]


def test_try_save_trace_uses_configured_path(
    tmp_path,
    monkeypatch,
    sample_trace,
):
    path = tmp_path / "configured.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(path))

    assert try_save_trace(sample_trace) is True
    assert path.is_file()


def test_try_save_trace_explicit_path_takes_priority(
    tmp_path,
    monkeypatch,
    sample_trace,
):
    configured = tmp_path / "configured.jsonl"
    explicit = tmp_path / "explicit.jsonl"

    monkeypatch.setenv("TRACE_STORE_PATH", str(configured))

    assert try_save_trace(sample_trace, explicit) is True
    assert explicit.is_file()
    assert not configured.exists()


@pytest.mark.parametrize(
    "error",
    [
        PermissionError("Permission denied"),
        OSError("Disk full"),
        ValueError("Invalid JSON"),
        TypeError("Serialization failed"),
        RuntimeError("Unexpected failure"),
    ],
)
def test_try_save_trace_handles_errors(
    monkeypatch,
    tmp_path,
    sample_trace,
    error,
    caplog,
):
    mock_save = Mock(side_effect=error)

    monkeypatch.setattr(trace_store, "save_trace", mock_save)

    path = tmp_path / "traces.jsonl"

    with caplog.at_level(logging.WARNING):
        result = try_save_trace(sample_trace, path)

    assert result is False
    mock_save.assert_called_once_with(sample_trace, path)

    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert "Failed to persist trace" in caplog.text
    assert sample_trace.trace_id in caplog.text
    assert type(error).__name__ in caplog.text


def test_try_save_trace_handles_path_resolution_failure(
    monkeypatch,
    sample_trace,
):
    mock_path = Mock(side_effect=RuntimeError("Invalid configuration"))
    mock_save = Mock()

    monkeypatch.setattr(trace_store, "get_trace_store_path", mock_path)
    monkeypatch.setattr(trace_store, "save_trace", mock_save)

    assert try_save_trace(sample_trace) is False

    mock_path.assert_called_once_with()
    mock_save.assert_not_called()


def test_try_save_trace_does_not_log_sensitive_information(
    monkeypatch,
    sample_trace,
    tmp_path,
    caplog,
):
    sensitive_message = "secret-api-key-12345"

    mock_save = Mock(
        side_effect=ValueError(sensitive_message),
    )

    monkeypatch.setattr(trace_store, "save_trace", mock_save)

    with caplog.at_level(logging.WARNING):
        result = try_save_trace(
            sample_trace,
            tmp_path / "traces.jsonl",
        )

    assert result is False
    assert "ValueError" in caplog.text
    assert sensitive_message not in caplog.text


@pytest.mark.parametrize(
    "exception_type",
    [KeyboardInterrupt, SystemExit],
)
def test_try_save_trace_propagates_system_exceptions(
    monkeypatch,
    sample_trace,
    tmp_path,
    exception_type,
):
    mock_save = Mock(side_effect=exception_type())

    monkeypatch.setattr(trace_store, "save_trace", mock_save)

    with pytest.raises(exception_type):
        try_save_trace(
            sample_trace,
            tmp_path / "traces.jsonl",
        )
