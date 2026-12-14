import pytest
from pydantic import ValidationError

from financial_research_copilot.api.schemas import (
    AgentRequest,
    AgentResponse,
    HealthResponse,
    RAGRequest,
    RAGResponse,
    ResearchRequest,
    SourceResponse,
    ToolResultResponse,
)


def test_research_request_valid():
    request = ResearchRequest(question="Apple revenue")

    assert request.question == "Apple revenue"


@pytest.mark.parametrize(
    "question,expected",
    [
        ("  Apple revenue  ", "Apple revenue"),
        ("\nApple revenue\n", "Apple revenue"),
        ("\tApple revenue\t", "Apple revenue"),
    ],
)
def test_research_request_normalizes_question(question, expected):
    request = ResearchRequest(question=question)

    assert request.question == expected


@pytest.mark.parametrize(
    "question",
    ["", " ", "\n\t", None, 123, [], {}],
)
def test_research_request_rejects_invalid_question(question):
    with pytest.raises(ValidationError):
        ResearchRequest(question=question)


@pytest.mark.parametrize("length", [1, 2000])
def test_research_request_accepts_length_boundaries(length):
    request = ResearchRequest(question="a" * length)

    assert len(request.question) == length


def test_research_request_rejects_long_question():
    with pytest.raises(ValidationError):
        ResearchRequest(question="a" * 2001)


def test_research_request_strips_before_length_validation():
    request = ResearchRequest(question="  " + "a" * 2000 + "  ")

    assert len(request.question) == 2000


def test_research_request_requires_question():
    with pytest.raises(ValidationError):
        ResearchRequest()


def test_research_request_rejects_extra_fields():
    with pytest.raises(ValidationError) as exc_info:
        ResearchRequest(
            question="Apple revenue",
            unexpected=True,
        )

    assert exc_info.value.errors()[0]["type"] == "extra_forbidden"


def test_rag_request_defaults():
    request = RAGRequest(question="Apple revenue")

    assert request.k == 3


@pytest.mark.parametrize("k", [1, 5, 10])
def test_rag_request_accepts_valid_k(k):
    request = RAGRequest(question="Apple revenue", k=k)

    assert request.k == k


@pytest.mark.parametrize("k", [0, -1, 11, 3.5, None])
def test_rag_request_rejects_invalid_k(k):
    with pytest.raises(ValidationError):
        RAGRequest(question="Apple revenue", k=k)


def test_rag_request_inherits_normalization():
    request = RAGRequest(question="  Apple revenue  ")

    assert request.question == "Apple revenue"


def test_rag_request_inherits_extra_field_validation():
    with pytest.raises(ValidationError):
        RAGRequest(
            question="Apple revenue",
            max_iterations=5,
        )


def test_agent_request_defaults():
    request = AgentRequest(question="Apple revenue")

    assert request.max_iterations == 5
    assert request.max_tool_calls == 10


@pytest.mark.parametrize(
    "max_iterations,max_tool_calls",
    [
        (0, 0),
        (1, 1),
        (5, 10),
        (10, 20),
    ],
)
def test_agent_request_accepts_valid_limits(
    max_iterations,
    max_tool_calls,
):
    request = AgentRequest(
        question="Apple revenue",
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    assert request.max_iterations == max_iterations
    assert request.max_tool_calls == max_tool_calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_iterations", -1),
        ("max_iterations", 11),
        ("max_iterations", 2.5),
        ("max_iterations", None),
        ("max_tool_calls", -1),
        ("max_tool_calls", 21),
        ("max_tool_calls", 2.5),
        ("max_tool_calls", None),
    ],
)
def test_agent_request_rejects_invalid_limits(field, value):
    with pytest.raises(ValidationError):
        AgentRequest(
            question="Apple revenue",
            **{field: value},
        )


def test_agent_request_inherits_normalization():
    request = AgentRequest(question="  Apple revenue  ")

    assert request.question == "Apple revenue"


def test_agent_request_inherits_extra_field_validation():
    with pytest.raises(ValidationError):
        AgentRequest(question="Apple revenue", k=3)


def test_source_response():
    source = SourceResponse(
        source_number=1,
        chunk_id="chunk-001",
        text="Apple gross margin was 48.8%.",
    )

    assert source.source_number == 1
    assert source.chunk_id == "chunk-001"
    assert source.text == "Apple gross margin was 48.8%."


def test_source_response_requires_fields():
    with pytest.raises(ValidationError):
        SourceResponse(source_number=1)


def test_rag_response_nested_validation():
    response = RAGResponse(
        answer="Apple gross margin was 48.8%. [Source 1]",
        sources=[
            {
                "source_number": 1,
                "chunk_id": "chunk-001",
                "text": "Total gross margin percentage 48.8%.",
            }
        ],
        cited_sources=[1],
        citations_valid=True,
        insufficient_evidence=False,
    )

    assert isinstance(response.sources[0], SourceResponse)
    assert response.sources[0].source_number == 1
    assert response.cited_sources == [1]
    assert response.citations_valid is True
    assert response.insufficient_evidence is False


def test_rag_response_insufficient_evidence():
    response = RAGResponse(
        answer="Insufficient evidence.",
        sources=[],
        cited_sources=[],
        citations_valid=True,
        insufficient_evidence=True,
    )

    assert response.insufficient_evidence is True
    assert response.sources == []
    assert response.cited_sources == []


def test_rag_response_rejects_invalid_nested_source():
    with pytest.raises(ValidationError):
        RAGResponse(
            answer="Example answer",
            sources=[{"source_number": 1}],
            cited_sources=[1],
            citations_valid=True,
            insufficient_evidence=False,
        )


@pytest.mark.parametrize(
    "output",
    [
        20.0,
        {"form": "10-K"},
        [{"chunk_id": "chunk-001"}],
    ],
)
def test_tool_result_accepts_different_output_types(output):
    result = ToolResultResponse(
        name="example_tool",
        success=True,
        output=output,
    )

    assert result.output == output
    assert result.error_type is None
    assert result.error_message is None


def test_tool_result_failure():
    result = ToolResultResponse(
        name="calculate_percentage_change",
        success=False,
        error_type="InvalidInputError",
        error_message="Old value is zero",
    )

    assert result.success is False
    assert result.output is None
    assert result.error_type == "InvalidInputError"
    assert result.error_message == "Old value is zero"


def test_tool_result_optional_defaults():
    result = ToolResultResponse(
        name="example_tool",
        success=True,
    )

    assert result.output is None
    assert result.error_type is None
    assert result.error_message is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"success": True},
        {"name": "example_tool"},
    ],
)
def test_tool_result_requires_fields(arguments):
    with pytest.raises(ValidationError):
        ToolResultResponse(**arguments)


def test_agent_response_nested_validation():
    response = AgentResponse(
        answer="The percentage change is 20%.",
        iterations=1,
        tool_calls=1,
        tool_results=[
            {
                "name": "calculate_percentage_change",
                "success": True,
                "output": 20.0,
            }
        ],
    )

    assert isinstance(
        response.tool_results[0],
        ToolResultResponse,
    )
    assert response.iterations == 1
    assert response.tool_calls == 1
    assert response.tool_results[0].output == 20.0


def test_agent_response_direct_answer():
    response = AgentResponse(
        answer="Gross margin measures gross profitability.",
        iterations=0,
        tool_calls=0,
        tool_results=[],
    )

    assert response.iterations == 0
    assert response.tool_calls == 0
    assert response.tool_results == []


def test_agent_response_json_serialization():
    response = AgentResponse(
        answer="The percentage change is 20%.",
        iterations=1,
        tool_calls=1,
        tool_results=[
            ToolResultResponse(
                name="calculate_percentage_change",
                success=True,
                output=20.0,
            )
        ],
    )

    assert response.model_dump(mode="json") == {
        "answer": "The percentage change is 20%.",
        "iterations": 1,
        "tool_calls": 1,
        "tool_results": [
            {
                "name": "calculate_percentage_change",
                "success": True,
                "output": 20.0,
                "error_type": None,
                "error_message": None,
            }
        ],
    }


def test_agent_response_json_round_trip():
    original = AgentResponse(
        answer="Example answer",
        iterations=0,
        tool_calls=0,
        tool_results=[],
    )

    serialized = original.model_dump_json()
    restored = AgentResponse.model_validate_json(serialized)

    assert restored == original


def test_health_response_default():
    response = HealthResponse()

    assert response.status == "ok"


def test_health_response_serialization():
    assert HealthResponse().model_dump() == {
        "status": "ok",
    }


@pytest.mark.parametrize(
    "status",
    ["error", "healthy", "", None],
)
def test_health_response_rejects_invalid_status(status):
    with pytest.raises(ValidationError):
        HealthResponse(status=status)
