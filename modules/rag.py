"""Shared orchestration for retrieval, evidence checks, and grounded answers."""

from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, List

from modules.answering import extract_answer
from modules.evidence import has_sufficient_evidence
from modules.generator import LLMError, generate_answer
from modules.models import RetrievedDocument

if TYPE_CHECKING:
    from modules.retrieval_engine import RetrievalEngine


class RAGPipeline:
    """Run the same retrieval-to-answer flow for every application interface."""

    def __init__(self, engine: "RetrievalEngine"):
        self.engine = engine

    def ask(self, query: str, k: int = 5) -> Dict[str, Any]:
        documents: List[RetrievedDocument] = self.engine.retrieve(query, k=k, use_expansion=True)
        supported = has_sufficient_evidence(query, documents)
        answer = None
        citations = []
        generation_error = None

        if supported:
            answer = extract_answer(query, documents)
            if answer:
                citation = re.search(r"\[(\d+)\]", answer)
                citations = [int(citation.group(1))] if citation else []
            else:
                try:
                    generated = generate_answer(query, documents)
                    answer = generated["answer"]
                    citations = generated["citations"]
                except LLMError as error:
                    generation_error = str(error)

        return {
            "answer": answer,
            "citations": citations,
            "query": query,
            "supported": supported,
            "generation_error": generation_error,
            "message": None if supported else (
                "This question is outside the scope of this system, or the indexed files do not provide "
                "enough evidence. Its focus is the Ghana budget and election data in the available files."
            ),
            "results": documents,
        }


def create_rag_pipeline() -> RAGPipeline:
    """Load the shared corpus and build the retrieval index once per app process."""
    from modules.chunker import ensure_processed_chunks
    from modules.retrieval_engine import RetrievalEngine

    project_root = Path(__file__).resolve().parent.parent
    chunks = ensure_processed_chunks(
        output_path=project_root / "processed_chunks.json",
        csv_path=project_root / "Ghana_Election_Result.csv",
        budget_path=project_root / "cleaned_budget_text.txt",
    )
    if not chunks:
        raise ValueError("The corpus is empty; provide budget text or election data before starting the RAG app.")

    engine = RetrievalEngine()
    engine.index(chunks)
    return RAGPipeline(engine)
