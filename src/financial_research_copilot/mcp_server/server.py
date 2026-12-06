from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from financial_research_copilot.tools.calculator import (
    calculate_percentage_change as calculate_change,
)
from financial_research_copilot.tools.filing_metadata import (
    get_latest_filing as get_filing,
)
from financial_research_copilot.tools.filing_search import search_filings as search

mcp = FastMCP("financial-research-copilot")


@mcp.tool()
def calculate_percentage_change(old_value: float, new_value: float) -> float:
    """Calculate the relative percentage change from an old value
    to a new value. The old value must be nonzero.
    """
    return calculate_change(old_value, new_value)


@mcp.tool()
def search_filings(
    query: Annotated[str, Field(min_length=1)],
    k: Annotated[int, Field(ge=1, le=10)] = 3,
) -> list[dict[str, Any]]:
    """Search the locally indexed Apple 10-K for relevant financial
    information.

    Return up to k ranked chunks containing filing text, similarity
    scores, filing metadata, and source URLs.
    """
    return search(query, k)


@mcp.tool()
def get_latest_filing(
    cik: Annotated[str, Field(pattern=r"^[0-9]{1,10}$")],
    form_type: Literal["10-K", "10-Q"],
) -> dict[str, Any]:
    """Retrieve the latest SEC 10-K or 10-Q filing metadata for a
    company identified by its CIK.

    Return the filing date, accession number, primary document,
    and SEC source URL.
    """
    return get_filing(cik, form_type)


if __name__ == "__main__":
    load_dotenv()
    mcp.run(transport="stdio")
