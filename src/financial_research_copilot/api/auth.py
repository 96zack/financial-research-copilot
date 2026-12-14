import os
import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


def get_expected_api_key() -> str:
    return os.getenv("COPILOT_API_KEY", default="").strip()


def require_api_key(
    api_key: str | None = Security(api_key_header),
) -> None:
    expected_key = get_expected_api_key()

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )

    if not api_key or not secrets.compare_digest(
        expected_key.encode("utf-8"),
        api_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "APIKey"},
        )
