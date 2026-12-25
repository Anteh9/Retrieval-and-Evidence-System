from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from modules.rag import RAGPipeline

app = FastAPI(title="Custom RAG API")


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    from modules.rag import create_rag_pipeline

    return create_rag_pipeline()


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query_documents(payload: QueryRequest):
    response = get_pipeline().ask(payload.query.strip(), k=payload.k)
    response["results"] = [
        {
            "source": document.source,
            "text": document.text,
            "vector_score": round(document.vector_score, 4),
            "keyword_score": round(document.keyword_score, 4),
            "combined_score": round(document.combined_score, 4),
        }
        for document in response["results"]
    ]
    return response
