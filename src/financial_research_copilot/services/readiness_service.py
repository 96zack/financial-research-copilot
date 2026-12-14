import os

from financial_research_copilot.api.auth import get_expected_api_key
from financial_research_copilot.tools.filing_search import get_vector_store_dir


def check_vector_store() -> bool:
    storage_dir = get_vector_store_dir()
    required_files = (
        "manifest.json",
        "embeddings.npz",
        "chunks.json",
    )

    return all((storage_dir / filename).is_file() for filename in required_files)


def check_llm_configuration() -> bool:
    api = os.getenv("OPENAI_API_KEY", default="")
    stripped_api = api.strip()
    if not stripped_api:
        return False
    return True


def check_auth_configuration() -> bool:
    return bool(get_expected_api_key())
