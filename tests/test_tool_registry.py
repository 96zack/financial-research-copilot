import inspect
import json

import pytest

from financial_research_copilot.exceptions import InvalidInputError
from financial_research_copilot.tools.calculator import (
    calculate_percentage_change,
)
from financial_research_copilot.tools.registry import (
    TOOL_REGISTRY,
    ToolSpec,
    get_tool,
    get_tool_schemas,
)
from financial_research_copilot.tools.schemas import (
    PERCENTAGE_CHANGE_TOOL,
)


def test_percentage_change_schema():
    schema = PERCENTAGE_CHANGE_TOOL

    assert schema["type"] == "function"
    assert schema["name"] == "calculate_percentage_change"
    assert schema["strict"] is True

    parameters = schema["parameters"]

    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False
    assert set(parameters["required"]) == {
        "old_value",
        "new_value",
    }

    for name in ["old_value", "new_value"]:
        assert parameters["properties"][name]["type"] == "number"


def test_get_registered_tool():
    tool = get_tool("calculate_percentage_change")

    assert isinstance(tool, ToolSpec)
    assert tool.name == "calculate_percentage_change"
    assert tool.schema == PERCENTAGE_CHANGE_TOOL
    assert tool.handler is calculate_percentage_change


def test_get_tool_schemas():
    schemas = get_tool_schemas()

    assert len(schemas) == len(TOOL_REGISTRY)
    assert PERCENTAGE_CHANGE_TOOL in schemas


@pytest.mark.parametrize(
    "name",
    ["unknown_tool", "", "print", "eval"],
)
def test_reject_unknown_tool(name):
    with pytest.raises(InvalidInputError, match="Unknown tool"):
        get_tool(name)


def test_execute_registered_handler():
    tool = get_tool("calculate_percentage_change")

    arguments = {
        "old_value": 100,
        "new_value": 120,
    }

    result = tool.handler(**arguments)

    assert result == pytest.approx(20.0)


def test_tool_schemas_are_json_serializable():
    schemas = get_tool_schemas()

    serialized = json.dumps(schemas)
    restored = json.loads(serialized)

    assert restored == schemas


def test_registry_names_are_consistent():
    for name, tool in TOOL_REGISTRY.items():
        assert name == tool.name
        assert name == tool.schema["name"]
        assert name == tool.handler.__name__


def test_schema_matches_handler_signature():
    for tool in TOOL_REGISTRY.values():
        signature = inspect.signature(tool.handler)

        handler_parameters = set(signature.parameters)
        schema_parameters = set(tool.schema["parameters"]["properties"])

        assert handler_parameters == schema_parameters


def test_all_three_tools_registered():
    assert set(TOOL_REGISTRY) == {
        "calculate_percentage_change",
        "search_filings",
        "get_latest_filing",
    }


@pytest.mark.parametrize(
    "name",
    [
        "calculate_percentage_change",
        "search_filings",
        "get_latest_filing",
    ],
)
def test_registered_tool_is_callable(name):
    tool = get_tool(name)

    assert callable(tool.handler)
    assert tool.name == tool.schema["name"]
    assert tool.schema["strict"] is True
