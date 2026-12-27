import json
import logging
import os
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from financial_research_copilot.observability.tracing import (
    Span,
    Trace,
)

TRACE_SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_TRACE_STORE_PATH = PROJECT_ROOT / "data" / "traces" / "traces.jsonl"
_write_lock = Lock()
logger = logging.getLogger(__name__)


def serialize_span(span: Span) -> dict[str, Any]:
    """Convert a completed span into a JSON-compatible dictionary."""

    span_dict = asdict(span)
    span_dict["started_at"] = span.started_at.isoformat()
    return span_dict


def serialize_trace(trace: Trace) -> dict[str, Any]:
    """Convert a complete trace into a versioned dictionary."""
    trace_dict = {"schema_version": TRACE_SCHEMA_VERSION, "trace_id": trace.trace_id}
    span_list = [serialize_span(s) for s in trace.spans]

    trace_dict["spans"] = span_list

    return trace_dict


def save_trace(
    trace: Trace,
    path: Path,
) -> None:
    """Append a completed trace to a JSONL file safely."""

    trace_dict = serialize_trace(trace)
    serialized = json.dumps(
        trace_dict,
        ensure_ascii=False,
        allow_nan=False,
    )
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with _write_lock:
        with path.open("a", encoding="UTF-8") as file:
            file.write(serialized + "\n")


def iter_traces(
    path: Path,
    *,
    strict: bool = False,
) -> Iterator[dict[str, Any]]:
    """Read JSONL trace records incrementally."""

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped_line = line.strip()
            if not stripped_line:
                continue

            try:
                parsed = json.loads(stripped_line)
                if not isinstance(parsed, dict):
                    raise ValueError("Trace record must be a dictionary")

            except ValueError as error:
                if strict:
                    raise ValueError(
                        f"Invalid trace record at line {line_number}"
                    ) from error
                else:
                    logger.warning(
                        "Skipping invalid trace record | line=%d error_type=%s",
                        line_number,
                        type(error).__name__,
                    )
                    continue

            yield parsed


def get_trace_store_path() -> Path:
    """Return the configured trace storage path."""
    path = os.getenv("TRACE_STORE_PATH", default="")
    stripped_result = path.strip()
    if not stripped_result:
        return DEFAULT_TRACE_STORE_PATH
    return Path(stripped_result)


def try_save_trace(
    trace: Trace,
    path: Path | None = None,
) -> bool:
    """Attempt to persist a trace without interrupting application execution."""

    try:
        if path is None:
            path = get_trace_store_path()
        save_trace(trace, path)
        return True

    except Exception as error:
        logger.warning(
            "Failed to persist trace | trace_id=%s error_type=%s",
            trace.trace_id,
            type(error).__name__,
        )

        return False
