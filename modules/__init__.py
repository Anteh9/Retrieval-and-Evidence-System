"""Core retrieval and RAG modules, imported on demand."""

from importlib import import_module

_EXPORTS = {
    "SentenceAwareChunker": "chunker",
    "build_processed_chunks": "chunker",
    "ensure_processed_chunks": "chunker",
    "EmbeddingPipeline": "embedding",
    "KeywordSearcher": "keyword_search",
    "RetrievedDocument": "models",
    "QueryExpander": "query_expansion",
    "ReRanker": "reranker",
    "RetrievalEngine": "retrieval_engine",
    "VectorStore": "vector_store",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module_name}"), name)
