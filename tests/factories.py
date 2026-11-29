from types import SimpleNamespace

import httpx
from openai import (
    APIConnectionError,
    AuthenticationError,
    RateLimitError,
)

from financial_research_copilot.models.chunk import (
    ChunkMetadata,
    DocumentChunk,
)
from financial_research_copilot.models.rag_response import (
    StructuredFinancialAnswer,
)


def make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            cik="0000320193",
            company_name="Apple Inc.",
            form="10-K",
            filing_date="2026-10-30",
            source_url="https://www.sec.gov/",
            chunk_index=0,
        ),
    )


def make_structured_llm_response(
    answer: str,
    cited_sources: list[int],
    insufficient_evidence: bool = False,
    *,
    input_tokens: int = 1000,
    output_tokens: int = 200,
) -> SimpleNamespace:
    """Build a simulated structured OpenAI response."""

    parsed_answer = StructuredFinancialAnswer(
        answer=answer,
        cited_sources=cited_sources,
        insufficient_evidence=insufficient_evidence,
    )

    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )

    return SimpleNamespace(output_parsed=parsed_answer, usage=usage)


def make_connection_error() -> APIConnectionError:
    request = httpx.Request(
        method="POST",
        url="https://api.openai.com/v1/responses",
    )

    return APIConnectionError(request=request)


def make_authentication_error() -> AuthenticationError:
    request = httpx.Request(
        method="POST",
        url="https://api.openai.com/v1/responses",
    )

    response = httpx.Response(status_code=401, request=request)

    return AuthenticationError(
        message="Invalid API key", response=response, body={"code": "invalid_api_key"}
    )


def make_rate_limit_error(
    code: str = "rate_limit_exceeded",
) -> RateLimitError:
    request = httpx.Request(
        method="POST",
        url="https://api.openai.com/v1/responses",
    )

    response = httpx.Response(status_code=429, request=request)

    return RateLimitError(
        message="Rate limit exceeded", response=response, body={"code": code}
    )
