import json
from unittest.mock import Mock

import httpx
import pytest

from financial_research_copilot.exceptions import (
    InvalidInputError,
    RetrievalError,
)
from financial_research_copilot.tools import filing_metadata


@pytest.fixture
def mock_sec(monkeypatch):
    monkeypatch.setenv(
        "SEC_USER_AGENT",
        "Test Research test@example.com",
    )

    submissions = {
        "filings": {
            "recent": {
                "form": ["10-Q", "10-K", "10-K"],
                "filingDate": [
                    "2026-08-01",
                    "2026-10-30",
                    "2025-10-31",
                ],
                "accessionNumber": [
                    "0000320193-26-000001",
                    "0000320193-26-000002",
                    "0000320193-25-000003",
                ],
                "primaryDocument": [
                    "quarterly.htm",
                    "annual-2026.htm",
                    "annual-2025.htm",
                ],
            }
        }
    }

    fetch = Mock(return_value=submissions)

    monkeypatch.setattr(
        filing_metadata,
        "get_company_submissions",
        fetch,
    )

    return fetch


def test_get_latest_filing(mock_sec):
    result = filing_metadata.get_latest_filing(
        cik="320193",
        form_type="10-K",
    )

    assert result["cik"] == "0000320193"
    assert result["form"] == "10-K"
    assert result["filing_date"] == "2026-10-30"
    assert result["primary_document"] == "annual-2026.htm"

    assert result["source_url"].endswith("/320193/000032019326000002/annual-2026.htm")

    mock_sec.assert_called_once_with(
        cik="0000320193",
        user_agent="Test Research test@example.com",
    )

    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "cik,form_type",
    [
        ("", "10-K"),
        ("AAPL", "10-K"),
        ("12345678901", "10-K"),
        ("-320193", "10-K"),
        ("３２０１９３", "10-K"),
        ("320193", "8-K"),
    ],
)
def test_invalid_metadata_inputs(
    cik,
    form_type,
    mock_sec,
):
    with pytest.raises(InvalidInputError):
        filing_metadata.get_latest_filing(cik, form_type)

    mock_sec.assert_not_called()


def test_missing_user_agent(monkeypatch, mock_sec):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)

    with pytest.raises(RetrievalError):
        filing_metadata.get_latest_filing(
            "320193",
            "10-K",
        )

    mock_sec.assert_not_called()


def test_sec_connection_failure(mock_sec):
    mock_sec.side_effect = httpx.ConnectError("Connection failed")

    with pytest.raises(RetrievalError) as exc_info:
        filing_metadata.get_latest_filing(
            "320193",
            "10-K",
        )

    assert isinstance(
        exc_info.value.__cause__,
        httpx.ConnectError,
    )


def test_no_matching_filing(mock_sec):
    mock_sec.return_value = {
        "filings": {
            "recent": {
                "form": [],
            }
        }
    }

    with pytest.raises(RetrievalError) as exc_info:
        filing_metadata.get_latest_filing(
            "320193",
            "10-K",
        )

    assert isinstance(
        exc_info.value.__cause__,
        ValueError,
    )
