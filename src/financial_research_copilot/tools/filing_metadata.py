import os
from typing import Any

import httpx

from financial_research_copilot.exceptions import (
    InvalidInputError,
    RetrievalError,
)
from financial_research_copilot.ingestion.sec_client import (
    build_filing_url,
    get_company_submissions,
)
from financial_research_copilot.ingestion.sec_client import (
    get_latest_filing as select_latest_filing,
)


def get_latest_filing(
    cik: str,
    form_type: str,
) -> dict[str, Any]:
    """Retrieve the latest SEC filing metadata for a company."""

    if not (cik.isascii() and cik.isdigit() and 1 <= len(cik) <= 10):
        raise InvalidInputError("Invalid CIK")

    if form_type not in ("10-K", "10-Q"):
        raise InvalidInputError("Unsupported filing type")
    normalized_cik = cik.zfill(10)

    user_agent = os.getenv("SEC_USER_AGENT")
    if not user_agent or not user_agent.strip():
        raise RetrievalError("SEC_USER_AGENT is missing")

    try:
        submissions = get_company_submissions(
            cik=normalized_cik,
            user_agent=user_agent,
        )
    except httpx.HTTPError as error:
        raise RetrievalError("Failed to retrieve SEC submissions") from error

    try:
        filing = select_latest_filing(submissions=submissions, form_type=form_type)
    except ValueError as error:
        raise RetrievalError("Failed to get latest filing") from error

    url = build_filing_url(
        cik=normalized_cik,
        accession_number=filing["accession_number"],
        primary_document=filing["primary_document"],
    )

    return {
        "cik": normalized_cik,
        **filing,
        "source_url": url,
    }
