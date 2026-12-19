"""Online demo: ONE service = FastAPI (JSON API) + the Gradio chat page, on one link.

  /          Gradio chat page (English or Bangla)
  /health    status          /docs   API docs
  /retrieve  records only     /answer   RAG answer (English)     /answer_bangla   Bangla "flip"
  /suggest   autocomplete

Data: v2 English TAQA records (deploy/data, made by build_data.py). Retrieval: time-aware (default), vector,
hybrid or BM25 over FAISS HNSW + BM25. Answers: Groq gpt-oss-20b. Cross-encoder re-rank: off.
Settings come ONLY from environment variables:
  GROQ_API_KEY (required for answers), LLM_MODEL (default openai/gpt-oss-20b),
  MAX_QUESTIONS_PER_HOUR (default 30 per visitor), APP_USERNAME + APP_PASSWORD (optional login).
Start locally:  uvicorn app:app --port 8000   (inside the deploy folder)
"""
import os
import threading
import time
from collections import defaultdict, deque
from typing import List, Literal, Optional

import gradio as gr
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import bangla
import rag
from engine import get_engine

MAX_PER_HOUR = int(os.getenv("MAX_QUESTIONS_PER_HOUR", "30"))
N_RECORDS = 6029

app = FastAPI(title="TARAG-488 Crop Pest and Disease RAG Assistant (v2 English)", version="2.0")


# ---------------- simple per-visitor limit, so a public link cannot use up the Groq key ----------------
_calls = defaultdict(deque)
_lock = threading.Lock()


def _visitor(request):
    if request is None:
        return "local"
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _allow(request):
    now, key = time.time(), _visitor(request)
    with _lock:
        q = _calls[key]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= MAX_PER_HOUR:
            return False
        q.append(now)
        return True


# ---------------- API ----------------
class Query(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    method: Literal["time_aware", "vector", "hybrid", "bm25"] = "time_aware"
    disease_filter: Optional[str] = None
    time_filter: Optional[str] = None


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


def _retrieve(q: Query, search_text=None):
    filters = {"disease": q.disease_filter, "time": q.time_filter}
    hits, ms = get_engine().search(search_text or q.question, k=q.top_k, method=q.method,
                                   filters=filters if any(filters.values()) else None)
    settings = {**q.model_dump(exclude={"question"}), "index": "hnsw", "model": "minilm (ONNX)", "data": "v2"}
    return hits, ms, settings


def _answer(q: Query):
    hits, ms, settings = _retrieve(q)
    base = {"question": q.question, "settings": settings, "retrieval_ms": round(ms, 2), "sources": hits,
            "llm_model": rag.LLM_MODEL, "lang": "en"}
    if not hits:
        return {**base, "answer": rag.NOT_FOUND + " (No record matched the filters.)", "llm_ms": 0.0}
    t = time.perf_counter()
    try:
        text = rag.rag_answer(q.question, hits)
    except Exception as e:
        text = f"LLM call failed, the retrieved records are shown below. Reason: {e}"
    return {**base, "answer": text, "llm_ms": round((time.perf_counter() - t) * 1000, 1)}


def _answer_bangla(q: Query):
    if not bangla.is_bangla(q.question):
        return _answer(q)
    t = time.perf_counter()
    question_en, search_text, pests = bangla.question_to_english(q.question)
    tr_q_ms = (time.perf_counter() - t) * 1000
    hits, ms, settings = _retrieve(q, search_text)
    base = {"question": q.question, "question_en": question_en, "search_text": search_text, "pests_found": pests,
            "settings": settings, "retrieval_ms": round(ms, 2), "sources": hits, "llm_model": rag.LLM_MODEL,
            "translate_model": bangla.TRANSLATE_MODEL, "lang": "bn", "translate_question_ms": round(tr_q_ms, 1)}
    if not hits:
        return {**base, "answer": "কোনো রেকর্ড পাওয়া যায়নি। (No record matched.)", "answer_en": rag.NOT_FOUND,
                "missing_in_bangla": [], "llm_ms": 0.0, "translate_answer_ms": 0.0}
    t = time.perf_counter()
    try:
        answer_en = rag.rag_answer(search_text, hits)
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


@app.on_event("startup")
def warm_up():
    get_engine().search("warm up", k=1, method="time_aware")


@app.get("/health")
def health():
    e = get_engine()
    return {"status": "healthy", "chunks": len(e.text), "embedding_dim": int(e.emb.shape[1]), "index": "hnsw",
            "data": "v2 English", "llm_model": rag.LLM_MODEL, "api_key_set": bool(rag.LLM_API_KEY)}


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(q: Query):
    hits, ms, settings = _retrieve(q)
    return {"question": q.question, "settings": settings, "retrieval_ms": round(ms, 2), "sources": hits}


@app.post("/answer", response_model=AnswerResponse)
def answer(q: Query, request: Request):
    if not _allow(request):
        raise HTTPException(429, f"Limit of {MAX_PER_HOUR} questions per hour reached. Try again later.")
    return _answer(q)


@app.post("/answer_bangla")
def answer_bangla(q: Query, request: Request):
    if not _allow(request):
        raise HTTPException(429, f"Limit of {MAX_PER_HOUR} questions per hour reached. Try again later.")
    try:
        return _answer_bangla(q)
    except Exception as e:
        raise HTTPException(502, f"Translation of the question failed: {e}")


@app.get("/suggest")
def suggest(text: str, k: int = 8):
    return [{"label": a, "question": b} for a, b in bangla.suggest(text, min(k, 20))]


# ---------------- Gradio page (calls the functions above directly, no second server) ----------------
EXAMPLES = [
    "During the initial outbreak period of mites, is hawthorn leaf mite likely to get sick? What should I do in advance?",
    "How can banana crown rot be managed after harvesting?",
    "It's mid-June. How should rice bug be managed to prevent occurrence?",
    "In winter, what management practices should be followed to prevent side-feeding mites?",
    "জুনের মাঝামাঝি ধানের বাদামি গাছফড়িং দমনে কী করব?",
]
COLS = ["rank", "source_doc", "disease", "time", "score", "text"]


def _table(rows):
    return [[r[c] for c in COLS] for r in rows]


def ask(question, history, method, k, disease_f, time_f, lang, request: gr.Request):
    history = history or []
    if not question or len(question.strip()) < 3:
        return history, [], "Please type a question."
    if not _allow(request):
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": f"Limit of {MAX_PER_HOUR} questions per hour reached. "
                                                     "Please try again later."}]
        return history, [], ""
    q = Query(question=question.strip()[:1000], top_k=int(k), method=method,
              disease_filter=disease_f or None, time_filter=time_f or None)
    try:
        res = _answer_bangla(q) if lang.startswith("Auto") else _answer(q)
    except Exception as e:
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": f"Error: {e}"}]
        return history, [], ""
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": res["answer"]}]
    info = (f"Retrieval: **{res['retrieval_ms']} ms** | LLM: {res['llm_model']} {res['llm_ms']} ms | "
            f"method={method}, index=hnsw, model=all-MiniLM-L6-v2 (ONNX), k={k}, data=v2 English")
    if res.get("lang") == "bn":
        info += (f"\n\n**Bangla flip** (translator {res['translate_model']})  \n"
                 f"1. Question in English: *{res['question_en']}*  \n"
                 f"2. Pest names found in the Bangla question: {', '.join(res['pests_found']) or 'none'}  \n"
                 f"3. Search text: *{res['search_text']}*")
        if res.get("missing_in_bangla"):
            info += f"  \n⚠️ Not kept in the Bangla answer: {', '.join(res['missing_in_bangla'])}. Check the English answer."
        info += "\n\n<details><summary>English answer (before translation)</summary>\n\n" + \
            (res.get("answer_en") or "") + "\n\n</details>"
    return history, _table(res["sources"]), info


def show_suggestions(text):
    pairs = bangla.suggest(text, k=8) if text and len(text.strip()) >= 2 else []
    if not pairs:
        return gr.Radio(choices=[], value=None, visible=False), {}
    return gr.Radio(choices=[a for a, _ in pairs], value=None, visible=True), dict(pairs)


def pick_suggestion(label, mapping):
    return mapping.get(label, ""), gr.Radio(choices=[], value=None, visible=False)


def hide_suggestions():
    return gr.Radio(choices=[], value=None, visible=False)


with gr.Blocks(title="TARAG-488 Crop Pest and Disease Assistant") as demo:
    gr.Markdown("# Crop Pest and Disease Assistant (TARAG-488)\n"
                f"Time-aware RAG over {N_RECORDS:,} crop protection records (v2 English translation). "
                "Every answer cites the record IDs shown in the table below. Research demo, not farming advice.")
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(label="Chat", height=420)
            q_box = gr.Textbox(label="Your question / আপনার প্রশ্ন (English or বাংলা)", placeholder=EXAMPLES[0], lines=2)
            sugg = gr.Radio(choices=[], label="Suggestions (click one) / পরামর্শ", visible=False)
            sugg_map = gr.State({})
            with gr.Row():
                send = gr.Button("Ask", variant="primary")
                clear = gr.Button("Clear chat")
            gr.Examples(EXAMPLES, inputs=q_box)
        with gr.Column(scale=1):
            lang = gr.Radio(["Auto (Bangla question -> Bangla answer)", "English only"],
                            value="Auto (Bangla question -> Bangla answer)", label="Language")
            gr.Markdown("### Retrieval settings")
            method = gr.Dropdown(["time_aware", "vector", "hybrid", "bm25"], value="time_aware", label="Method")
            k = gr.Slider(1, 10, value=5, step=1, label="Top-k records")
            disease_f = gr.Textbox(label="Filter: pest/disease contains", placeholder="e.g. mite")
            time_f = gr.Textbox(label="Filter: time contains", placeholder="e.g. June")
    info = gr.Markdown()
    sources = gr.Dataframe(headers=COLS, label="Retrieved records (sources and scores)", wrap=True)
    inputs = [q_box, chat, method, k, disease_f, time_f, lang]
    outputs = [chat, sources, info]
    send.click(ask, inputs, outputs).then(lambda: "", None, q_box).then(hide_suggestions, None, sugg)
    q_box.submit(ask, inputs, outputs).then(lambda: "", None, q_box).then(hide_suggestions, None, sugg)
    q_box.input(show_suggestions, q_box, [sugg, sugg_map], show_progress="hidden", trigger_mode="always_last")
    sugg.select(pick_suggestion, [sugg, sugg_map], [q_box, sugg])
    clear.click(lambda: ([], [], ""), None, outputs)

demo.queue(default_concurrency_limit=2, max_size=20)
_auth = (os.getenv("APP_USERNAME"), os.getenv("APP_PASSWORD"))
app = gr.mount_gradio_app(app, demo, path="/", ssr_mode=False, footer_links=["api"],
                          auth=_auth if all(_auth) else None)
