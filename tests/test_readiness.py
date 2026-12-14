from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from financial_research_copilot.api import main
from financial_research_copilot.services import readiness_service

REQUIRED_FILES = (
    "manifest.json",
    "embeddings.npz",
    "chunks.json",
)


@pytest.fixture
def vector_store_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(
        readiness_service,
        "get_vector_store_dir",
        lambda: tmp_path,
    )
    return tmp_path


# 1. Vector store configuration


def test_vector_store_complete(vector_store_dir):
    for filename in REQUIRED_FILES:
        (vector_store_dir / filename).touch()

    assert readiness_service.check_vector_store() is True


@pytest.mark.parametrize("missing_file", REQUIRED_FILES)
def test_vector_store_missing_file(vector_store_dir, missing_file):
    for filename in REQUIRED_FILES:
        if filename != missing_file:
            (vector_store_dir / filename).touch()

    assert readiness_service.check_vector_store() is False


def test_vector_store_empty_directory(vector_store_dir):
    assert readiness_service.check_vector_store() is False


def test_vector_store_nonexistent_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        readiness_service,
        "get_vector_store_dir",
        lambda: tmp_path / "nonexistent",
    )

    assert readiness_service.check_vector_store() is False


def test_vector_store_directory_instead_of_file(vector_store_dir):
    for filename in REQUIRED_FILES:
        (vector_store_dir / filename).mkdir()

    assert readiness_service.check_vector_store() is False


# 2. LLM configuration


@pytest.mark.parametrize(
    "api_key, expected",
    [
        (None, False),
        ("", False),
        (" ", False),
        ("\t\n", False),
        ("test-key", True),
        (" test-key ", True),
    ],
)
def test_llm_configuration(monkeypatch, api_key, expected):
    if api_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", api_key)

    assert readiness_service.check_llm_configuration() is expected


# 3. Authentication configuration


@pytest.mark.parametrize(
    "api_key, expected",
    [
        (None, False),
        ("", False),
        (" ", False),
        ("\t\n", False),
        ("test-key", True),
        (" test-key ", True),
    ],
)
def test_auth_configuration(monkeypatch, api_key, expected):
    if api_key is None:
        monkeypatch.delenv("COPILOT_API_KEY", raising=False)
    else:
        monkeypatch.setenv("COPILOT_API_KEY", api_key)

    assert readiness_service.check_auth_configuration() is expected


# 4. Readiness endpoint


@pytest.mark.parametrize(
    "vector_store, llm_configured, auth_configured, expected_code, expected_status",
    [
        (True, True, True, 200, "ready"),
        (True, True, False, 503, "not_ready"),
        (True, False, True, 503, "not_ready"),
        (True, False, False, 503, "not_ready"),
        (False, True, True, 503, "not_ready"),
        (False, True, False, 503, "not_ready"),
        (False, False, True, 503, "not_ready"),
        (False, False, False, 503, "not_ready"),
    ],
)
def test_readiness_endpoint(
    monkeypatch,
    vector_store,
    llm_configured,
    auth_configured,
    expected_code,
    expected_status,
):
    vector_check = Mock(return_value=vector_store)
    llm_check = Mock(return_value=llm_configured)
    auth_check = Mock(return_value=auth_configured)

    monkeypatch.setattr(main, "check_vector_store", vector_check)
    monkeypatch.setattr(main, "check_llm_configuration", llm_check)
    monkeypatch.setattr(main, "check_auth_configuration", auth_check)

    with TestClient(main.app) as client:
        response = client.get("/ready")

    assert response.status_code == expected_code
    assert response.json() == {
        "status": expected_status,
        "vector_store": vector_store,
        "llm_configured": llm_configured,
        "auth_configured": auth_configured,
    }

    vector_check.assert_called_once_with()
    llm_check.assert_called_once_with()
    auth_check.assert_called_once_with()


# 5. Liveness independence


def test_liveness_independent_of_readiness(monkeypatch):
    monkeypatch.setattr(main, "check_vector_store", lambda: False)
    monkeypatch.setattr(main, "check_llm_configuration", lambda: False)
    monkeypatch.setattr(main, "check_auth_configuration", lambda: False)

    with TestClient(main.app) as client:
        assert client.get("/ready").status_code == 503

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
