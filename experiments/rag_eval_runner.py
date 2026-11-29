import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from sentence_transformers import SentenceTransformer

from experiments.rag_eval_dataset import EVAL_CASES, RAGEvalCase
from financial_research_copilot.evaluation.citation_metrics import (
    citation_coverage,
    citation_precision,
)
from financial_research_copilot.evaluation.grounding import (
    abstention_correct,
    grounding_score,
)
from financial_research_copilot.evaluation.grounding_judge import (
    evaluate_grounding,
)
from financial_research_copilot.exceptions import CopilotError
from financial_research_copilot.generation.rag_pipeline import (
    answer_question_structured,
    format_context,
)
from financial_research_copilot.models.chunk import DocumentChunk
from financial_research_copilot.observability.logging_config import configure_logging
from financial_research_copilot.retrieval.search import top_k_search
from financial_research_copilot.retrieval.vector_store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RAGEvalResult:
    case_id: str
    question: str
    answer: str

    citation_coverage: float
    citation_precision: float
    grounding_score: float

    citations_valid: bool
    insufficient_evidence: bool
    abstention_correct: bool


@dataclass(frozen=True)
class RAGEvalFailure:
    case_id: str
    question: str
    error_type: str
    error_message: str


@dataclass(frozen=True)
class RAGEvalRun:
    results: list[RAGEvalResult]
    failures: list[RAGEvalFailure]

    @property
    def total_cases(self) -> int:
        return len(self.results) + len(self.failures)

    @property
    def success_rate(self) -> float:
        if self.total_cases == 0:
            return 0.0

        return len(self.results) / self.total_cases


def evaluate_cases(
    cases: list[RAGEvalCase],
    evaluate: Callable[[RAGEvalCase], RAGEvalResult],
) -> RAGEvalRun:
    results: list[RAGEvalResult] = []
    failures: list[RAGEvalFailure] = []

    for c in cases:
        try:
            result = evaluate(c)
            results.append(result)
        except CopilotError as error:
            failure = RAGEvalFailure(
                case_id=c.case_id,
                question=c.question,
                error_type=type(error).__name__,
                error_message=str(error),
            )
            failures.append(failure)
            logger.warning(
                "Evaluation case failed | case_id=%s error_type=%s",
                c.case_id,
                type(error).__name__,
            )

    return RAGEvalRun(results=results, failures=failures)


def summarize_results(results: list[RAGEvalResult]) -> dict[str, float]:
    """Compute aggregate metrics across evaluation cases."""

    if not results:
        raise ValueError("results cannot be empty")

    cit_coverage, cit_precision, ground_score, abstention, validity = 0, 0, 0, 0, 0
    for r in results:
        # TODO 1:
        # Calculate average citation coverage.
        cit_coverage = cit_coverage + r.citation_coverage

        # TODO 2:
        # Calculate average citation precision.
        cit_precision = cit_precision + r.citation_precision

        # TODO 3:
        # Calculate average grounding score.
        ground_score = ground_score + r.grounding_score

        # TODO 4:
        # Calculate abstention accuracy.
        abstention = abstention + r.abstention_correct

        # TODO 5:
        # Calculate citation validity rate.
        validity = validity + r.citations_valid

    return {
        "citation_coverage": cit_coverage / len(results),
        "citation_precision": cit_precision / len(results),
        "grounding_score": ground_score / len(results),
        "abstention_accuracy": abstention / len(results),
        "citation_validity_rate": validity / len(results),
    }


def evaluate_case(
    case: RAGEvalCase,
    retrieved_chunks: list[DocumentChunk],
) -> RAGEvalResult:
    """Evaluate a single RAG evaluation case."""

    rag_response = answer_question_structured(
        question=case.question,
        retrieved_chunks=retrieved_chunks,
    )

    answer = rag_response.result.answer
    sources = rag_response.sources

    # TODO 1: Calculate citation coverage.
    coverage = citation_coverage(answer)

    # TODO 2: Calculate citation precision using
    # available source numbers.
    available_source_numbers = {source.source_number for source in sources}
    precision = citation_precision(answer, available_source_numbers)

    # TODO 3: Reconstruct the formatted context,
    # call evaluate_grounding(), and calculate grounding score.
    context = format_context([source.text for source in sources])

    grounding_evaluation = evaluate_grounding(
        answer=answer,
        context=context,
    )
    score = grounding_score(grounding_evaluation)

    # TODO 4: Check abstention correctness using
    # case.should_abstain.
    abstention_passed = abstention_correct(
        predicted_insufficient_evidence=rag_response.result.insufficient_evidence,
        expected_abstention=case.should_abstain,
    )

    # TODO 5: Construct and return RAGEvalResult.
    return RAGEvalResult(
        case_id=case.case_id,
        question=case.question,
        answer=answer,
        citation_coverage=coverage,
        citation_precision=precision,
        grounding_score=score,
        citations_valid=rag_response.citations_valid,
        insufficient_evidence=rag_response.result.insufficient_evidence,
        abstention_correct=abstention_passed,
    )


def run_evaluation(
    cases: list[RAGEvalCase],
    k: int = 3,
) -> RAGEvalRun:
    """Run RAG evaluation across multiple test cases."""

    project_root = Path(__file__).resolve().parents[1]

    store = VectorStore(str(project_root / "data" / "vector_store" / "apple_10k"))

    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    # 1. Load vector store once
    if not (Path(store.directory) / "manifest.json").exists():
        raise FileNotFoundError("Cached vector store not found")

    print("Loading cached embeddings...")
    document_embeddings, chunks = store.load(model_name)

    document_vectors = document_embeddings.tolist()

    # 2. Initialize embedding model once
    model = SentenceTransformer(
        model_name,
        device="cpu",
    )

    def evaluate_single_case(
        case: RAGEvalCase,
    ) -> RAGEvalResult:
        question_embedding = model.encode(
            case.question,
            show_progress_bar=False,
        )
        retrieval_result = top_k_search(
            query_vector=question_embedding.tolist(),
            document_vectors=document_vectors,
            k=k,
        )
        retrieved_chunks = [chunks[index] for index, _ in retrieval_result]

        return evaluate_case(case, retrieved_chunks)

    return evaluate_cases(cases=cases, evaluate=evaluate_single_case)


def save_evaluation_report(
    run: RAGEvalRun,
    output_path: Path,
    k: int,
) -> None:
    """Save evaluation quality and execution reliability metrics."""

    summary = summarize_results(run.results) if run.results else None

    execution = {
        "total_cases": run.total_cases,
        "successful_cases": len(run.results),
        "failed_cases": len(run.failures),
        "success_rate": run.success_rate,
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "generation_model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            "grounding_model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            "embedding_model": ("sentence-transformers/all-MiniLM-L6-v2"),
            "top_k": k,
        },
        "num_cases": run.total_cases,
        "execution": execution,
        "summary": summary,
        "results": [asdict(result) for result in run.results],
        "failures": [asdict(failure) for failure in run.failures],
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )


def main() -> None:
    configure_logging("INFO")

    k = 3
    run = run_evaluation(cases=EVAL_CASES, k=k)

    print("\nEvaluation Execution")
    print("-" * 40)
    print(f"Total cases:       {run.total_cases}")
    print(f"Successful cases:  {len(run.results)}")
    print(f"Failed cases:      {len(run.failures)}")
    print(f"Success rate:      {run.success_rate:.2%}")

    print("\nEvaluation Quality")
    print("-" * 40)

    if run.results:
        summary = summarize_results(run.results)

        for name, value in summary.items():
            print(f"{name:25s}: {value:.2%}")
    else:
        print("No successful evaluations.")

    project_root = Path(__file__).resolve().parents[1]

    output_path = project_root / "data" / "evaluation" / "rag_eval_reliability.json"

    save_evaluation_report(
        run=run,
        output_path=output_path,
        k=k,
    )

    print(f"\nReport saved to:\n{output_path}")


if __name__ == "__main__":
    main()
