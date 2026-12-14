from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from financial_research_copilot.api import concurrency, main
from financial_research_copilot.api.concurrency import (
    acquire_request_slot,
)


@pytest.fixture(autouse=True)
def isolated_semaphore(monkeypatch):
    semaphore = BoundedSemaphore(value=2)

    monkeypatch.setattr(
        concurrency,
        "request_semaphore",
        semaphore,
    )

    return semaphore


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", "test-key")

    with TestClient(
        main.app,
        headers={"X-API-Key": "test-key"},
    ) as test_client:
        yield test_client


# 1. Basic semaphore behavior


def test_acquire_available_slot():
    with acquire_request_slot():
        pass


def test_two_slots_available():
    with acquire_request_slot():
        with acquire_request_slot():
            pass


def test_reject_when_capacity_reached():
    with acquire_request_slot():
        with acquire_request_slot():
            with pytest.raises(HTTPException) as exc_info:
                with acquire_request_slot():
                    pytest.fail("Request should not execute")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == ("Server is busy. Please retry later.")
    assert exc_info.value.headers == {
        "Retry-After": "1",
    }


# 2. Resource cleanup


def test_slot_released_after_success():
    for _ in range(10):
        with acquire_request_slot():
            pass

    with acquire_request_slot():
        with acquire_request_slot():
            pass


def test_slot_released_after_exception():
    with pytest.raises(RuntimeError, match="Service failed"):
        with acquire_request_slot():
            raise RuntimeError("Service failed")

    with acquire_request_slot():
        with acquire_request_slot():
            pass


def test_rejected_request_does_not_release_slot():
    with acquire_request_slot():
        with acquire_request_slot():
            for _ in range(3):
                with pytest.raises(HTTPException):
                    with acquire_request_slot():
                        pytest.fail("Capacity exceeded")

    with acquire_request_slot():
        with acquire_request_slot():
            pass


# 3. HTTP integration


@pytest.mark.parametrize(
    "endpoint",
    ["/v1/rag", "/v1/agent"],
)
def test_busy_server_blocks_service(
    client,
    monkeypatch,
    endpoint,
):
    rag_service = Mock()
    agent_service = Mock()

    monkeypatch.setattr(main, "run_rag_service", rag_service)
    monkeypatch.setattr(main, "run_agent_service", agent_service)

    with acquire_request_slot():
        with acquire_request_slot():
            response = client.post(
                endpoint,
                json={"question": "Test question"},
            )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"

    rag_service.assert_not_called()
    agent_service.assert_not_called()


def test_health_available_when_server_busy(client):
    with acquire_request_slot():
        with acquire_request_slot():
            response = client.get("/health")

    assert response.status_code == 200


@pytest.mark.parametrize(
    "endpoint",
    ["/v1/rag", "/v1/agent"],
)
def test_authentication_precedes_concurrency(
    client,
    endpoint,
):
    with acquire_request_slot():
        with acquire_request_slot():
            response = client.post(
                endpoint,
                json={"question": "Test question"},
                headers={"X-API-Key": "wrong-key"},
            )

    assert response.status_code == 401


# 4. Deterministic multithreaded testing


def test_concurrent_requests_share_capacity(
    client,
    monkeypatch,
):
    rag_started = Event()
    agent_started = Event()
    release_requests = Event()

    def slow_rag_service(**kwargs):
        rag_started.set()

        if not release_requests.wait(timeout=10):
            raise TimeoutError("Test synchronization failed")

        return {
            "answer": "RAG answer",
            "sources": [],
            "cited_sources": [],
            "citations_valid": True,
            "insufficient_evidence": False,
        }

    def slow_agent_service(**kwargs):
        agent_started.set()

        if not release_requests.wait(timeout=10):
            raise TimeoutError("Test synchronization failed")

        return {
            "answer": "Agent answer",
            "iterations": 0,
            "tool_calls": 0,
            "tool_results": [],
        }

    monkeypatch.setattr(main, "run_rag_service", slow_rag_service)
    monkeypatch.setattr(main, "run_agent_service", slow_agent_service)

    payload = {"question": "Test question"}

    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            first = executor.submit(
                client.post,
                "/v1/rag",
                json=payload,
            )

            assert rag_started.wait(timeout=5)

            second = executor.submit(
                client.post,
                "/v1/agent",
                json=payload,
            )

            assert agent_started.wait(timeout=5)

            third = client.post(
                "/v1/rag",
                json=payload,
            )

            assert third.status_code == 503

        finally:
            release_requests.set()

        assert first.result(timeout=5).status_code == 200
        assert second.result(timeout=5).status_code == 200

    recovered = client.post(
        "/v1/rag",
        json=payload,
    )

    assert recovered.status_code == 200
