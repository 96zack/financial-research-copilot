from pathlib import Path

import pytest

from financial_research_copilot.tools.filing_search import (
    DEFAULT_VECTOR_STORE_DIR,
    get_vector_store_dir,
)


def test_missing_environment_variable(monkeypatch):
    monkeypatch.delenv("VECTOR_STORE_DIR", raising=False)

    assert get_vector_store_dir() == DEFAULT_VECTOR_STORE_DIR


@pytest.mark.parametrize("value", ["", " ", "   ", "\t\n"])
def test_blank_environment_variable(monkeypatch, value):
    monkeypatch.setenv("VECTOR_STORE_DIR", value)

    assert get_vector_store_dir() == DEFAULT_VECTOR_STORE_DIR


@pytest.mark.parametrize(
    "value, expected",
    [
        ("/app/data", Path("/app/data")),
        ("  /app/data  ", Path("/app/data")),
        ("\t/app/data\n", Path("/app/data")),
        ("data/vector_store", Path("data/vector_store")),
    ],
)
def test_custom_vector_store_dir(monkeypatch, value, expected):
    monkeypatch.setenv("VECTOR_STORE_DIR", value)

    result = get_vector_store_dir()

    assert isinstance(result, Path)
    assert result == expected


def test_configuration_read_at_call_time(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_DIR", "/first/path")
    assert get_vector_store_dir() == Path("/first/path")

    monkeypatch.setenv("VECTOR_STORE_DIR", "/second/path")
    assert get_vector_store_dir() == Path("/second/path")

    monkeypatch.delenv("VECTOR_STORE_DIR")
    assert get_vector_store_dir() == DEFAULT_VECTOR_STORE_DIR


def test_nonexistent_directory_is_accepted(monkeypatch, tmp_path):
    directory = tmp_path / "nonexistent"
    monkeypatch.setenv("VECTOR_STORE_DIR", str(directory))

    assert get_vector_store_dir() == directory
    assert not directory.exists()
