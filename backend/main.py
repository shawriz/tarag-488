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
from pipeline import bangla, rag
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


@app.post("/answer_bangla")
def answer_bangla(q: Query):
    """The Bangla "flip": Bangla question -> English -> search -> English answer -> Bangla answer.
    An English question simply goes through /answer."""
    if not bangla.is_bangla(q.question):
        return {**answer(q), "lang": "en"}
    t = time.perf_counter()
    try:
        question_en, search_text, pests = bangla.question_to_english(q.question)
    except Exception as e:
        raise HTTPException(502, f"Translation of the question failed: {e}")
    tr_q_ms = (time.perf_counter() - t) * 1000
    hits, ms, settings = _retrieve(q.model_copy(update={"question": search_text}))
    base = {"question": q.question, "question_en": question_en, "search_text": search_text, "pests_found": pests,
            "settings": settings, "retrieval_ms": round(ms, 2), "sources": hits, "llm_model": C.LLM_MODEL,
            "translate_model": bangla.TRANSLATE_MODEL, "lang": "bn", "translate_question_ms": round(tr_q_ms, 1)}
    if not hits:
        return {**base, "answer": "কোনো রেকর্ড পাওয়া যায়নি। (No record matched.)", "answer_en": rag.NOT_FOUND,
                "missing_in_bangla": [], "llm_ms": 0.0, "translate_answer_ms": 0.0}
    t = time.perf_counter()
    try:
        answer_en = rag.rag_answer(search_text, hits)     # English question + pest names found in the Bangla
    except Exception as e:
        return {**base, "answer": f"LLM call failed: {e}", "answer_en": "", "missing_in_bangla": [],
                "llm_ms": 0.0, "translate_answer_ms": 0.0}
    llm_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    try:
        answer_bn, missing = bangla.answer_to_bangla(answer_en, [h["disease"] for h in hits])
    except Exception as e:
        answer_bn, missing = f"(Bangla translation failed: {e})\n\n{answer_en}", []
    return {**base, "answer": answer_bn, "answer_en": answer_en, "missing_in_bangla": missing,
            "llm_ms": round(llm_ms, 1), "translate_answer_ms": round((time.perf_counter() - t) * 1000, 1)}


@app.get("/suggest")
def suggest(text: str, k: int = 8):
    """Autocomplete: pests (with crop and time) that match what the user has typed so far."""
    return [{"label": a, "question": b} for a, b in bangla.suggest(text, k)]


@app.post("/answer_llm_only")
def answer_llm_only(q: Query):
    t = time.perf_counter()
    try:
        text = rag.llm_only_answer(q.question)
    except Exception as e:
        text = f"LLM call failed. Reason: {e}"
    return {"question": q.question, "answer": text, "llm_model": C.LLM_MODEL,
            "llm_ms": round((time.perf_counter() - t) * 1000, 1)}
