PERCENTAGE_CHANGE_TOOL = {
    "type": "function",
    "name": "calculate_percentage_change",
    "description": (
        "Calculate the percentage change from an old value "
        "to a new value. Returns a percentage, not a decimal "
        "ratio. The old value must be nonzero."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "old_value": {
                "type": "number",
                "description": "The original value before the change.",
            },
            "new_value": {
                "type": "number",
                "description": "The updated value after the change.",
            },
        },
        "required": ["old_value", "new_value"],
        "additionalProperties": False,
    },
    "strict": True,
}

SEARCH_FILINGS_TOOL = {
    "type": "function",
    "name": "search_filings",
    "description": (
        "Search the locally indexed Apple 10-K filing "
        "for relevant financial information. "
        "Returns relevant excerpts, similarity scores, "
        "and source metadata. "
        "Currently only supports the indexed Apple filing."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The financial research query.",
            },
            "k": {
                "type": "integer",
                "description": "Number of excerpts to retrieve, from 1 to 10.",
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query", "k"],
        "additionalProperties": False,
    },
    "strict": True,
}

GET_LATEST_FILING_TOOL = {
    "type": "function",
    "name": "get_latest_filing",
    "description": (
        "Retrieve the latest SEC filing metadata for a company "
        "using its Central Index Key (CIK). "
        "Supports 10-K and 10-Q filings. "
        "Returns the filing date, accession number, "
        "primary document, and source URL."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "cik": {
                "type": "string",
                "description": (
                    "The company's SEC Central Index Key (CIK). "
                    "Must contain 1 to 10 ASCII digits."
                ),
                "pattern": "^[0-9]{1,10}$",
            },
            "form_type": {
                "type": "string",
                "description": "The SEC filing type.",
                "enum": ["10-K", "10-Q"],
            },
        },
        "required": ["cik", "form_type"],
        "additionalProperties": False,
    },
    "strict": True,
}
