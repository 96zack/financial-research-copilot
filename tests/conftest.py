import pytest


@pytest.fixture(autouse=True)
def isolate_trace_storage(monkeypatch, tmp_path):
    """Prevent tests from writing to application trace storage."""

    monkeypatch.setenv(
        "TRACE_STORE_PATH",
        str(tmp_path / "traces.jsonl"),
    )
