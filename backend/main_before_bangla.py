"""FastAPI backend (brief section 3.5):
question -> embed -> FAISS top-k -> (optional filter / hybrid / time-aware / re-rank)
-> prompt -> LLM answer grounded in the retrieved records, with citations.

Start:  uvicorn backend.main:app --port 8000      (or double-click run_backend.bat)
Docs:   http://127.0.0.1:8000/docs
"""
import sys
import time
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline import rag
from pipeline.retriever import get_retriever

app = FastAPI(title="TARAG-488 Crop Pest and Disease RAG Assistant", version="1.0")


class Query(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    model: Literal["minilm", "bge"] = C.DEFAULT_MODEL
    index: Literal["flat", "ivf", "pq", "ivfpq", "hnsw"] = C.DEFAULT_INDEX
    method: Literal["vector", "bm25", "hybrid", "time_aware"] = "time_aware"
    disease_filter: Optional[str] = None
    time_filter: Optional[str] = None
    rerank: bool = False


class Source(BaseModel):
    rank: int
    chunk_id: str
    source_doc: str
    disease: str
    time: str
    score: float
    text: str


class RetrieveResponse(BaseModel):
    question: str
    settings: dict
    retrieval_ms: float
    sources: List[Source]


class AnswerResponse(RetrieveResponse):
    answer: str
    llm_model: str
    llm_ms: float


def _retrieve(q: Query):
    r = get_retriever(q.model)
    filters = {"disease": q.disease_filter, "time": q.time_filter}
    hits, ms = r.search(q.question, k=q.top_k, method=q.method, index=q.index,
                        filters=filters if any(filters.values()) else None, rerank=q.rerank)
    settings = q.model_dump(exclude={"question"})
    return hits, ms, settings


@app.on_event("startup")
def warm_up():
    r = get_retriever(C.DEFAULT_MODEL)
    r.search("warm up", k=1, method="time_aware")


@app.get("/health")
def health():
    r = get_retriever(C.DEFAULT_MODEL)
    return {"status": "healthy", "chunks": len(r.chunks), "embedding_dim": int(r.emb.shape[1]),
            "default_index": C.DEFAULT_INDEX, "llm_model": C.LLM_MODEL, "api_key_set": bool(C.LLM_API_KEY)}


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(q: Query):
    hits, ms, settings = _retrieve(q)
    return {"question": q.question, "settings": settings, "retrieval_ms": round(ms, 2), "sources": hits}


@app.post("/answer", response_model=AnswerResponse)
def answer(q: Query):
    hits, ms, settings = _retrieve(q)
    if not hits:
        return {"question": q.question, "settings": settings, "retrieval_ms": round(ms, 2), "sources": [],
                "answer": rag.NOT_FOUND + " (No record matched the filters.)", "llm_model": C.LLM_MODEL,
                "llm_ms": 0.0}
    t = time.perf_counter()
    try:
        text = rag.rag_answer(q.question, hits)
    except Exception as e:      # still return the retrieved records so the demo shows them
        text = f"LLM call failed, retrieved records are shown below. Reason: {e}"
    return {"question": q.question, "settings": settings, "retrieval_ms": round(ms, 2), "sources": hits,
            "answer": text, "llm_model": C.LLM_MODEL, "llm_ms": round((time.perf_counter() - t) * 1000, 1)}


@app.post("/answer_llm_only")
def answer_llm_only(q: Query):
    t = time.perf_counter()
    try:
        text = rag.llm_only_answer(q.question)
    except Exception as e:
        text = f"LLM call failed. Reason: {e}"
    return {"question": q.question, "answer": text, "llm_model": C.LLM_MODEL,
            "llm_ms": round((time.perf_counter() - t) * 1000, 1)}
