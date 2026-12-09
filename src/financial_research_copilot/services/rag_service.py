from financial_research_copilot.api.schemas import (
    RAGResponse,
    SourceResponse,
)
from financial_research_copilot.generation.rag_pipeline import (
    answer_question_structured,
)
from financial_research_copilot.tools.filing_search import (
    retrieve_chunks,
)


def run_rag_service(
    question: str,
    k: int = 3,
) -> RAGResponse:
    retrieved_chunks = retrieve_chunks(question, k)
    chunks = [chunk for chunk, _ in retrieved_chunks]

    structured_answer = answer_question_structured(question, chunks)

    cit_sources = structured_answer.sources
    source_response = []
    for i in cit_sources:
        source_response.append(
            SourceResponse(
                source_number=i.source_number, chunk_id=i.chunk_id, text=i.text
            )
        )

    return RAGResponse(
        answer=structured_answer.result.answer,
        cited_sources=structured_answer.result.cited_sources,
        insufficient_evidence=structured_answer.result.insufficient_evidence,
        citations_valid=structured_answer.citations_valid,
        sources=source_response,
    )
