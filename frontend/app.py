"""Gradio chat front end (brief section 3.6). It talks to the FastAPI backend.

Start the backend first (run_backend.bat), then:  python frontend/app.py   (or run_frontend.bat)
Open: http://127.0.0.1:7860
"""
import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline import bangla

API = os.getenv("BACKEND_URL", C.BACKEND_URL)
EXAMPLES = [
    "During the initial outbreak period of mites, is hawthorn leaf mite likely to get sick? What should I do in advance?",
    "How can banana crown rot be managed after harvesting?",
    "It's mid-June. How should rice bug be managed to prevent occurrence?",
    "In winter, what management practices should be followed to prevent side-feeding mites?",
    "জুনের মাঝামাঝি ধানের বাদামি গাছফড়িং দমনে কী করব?",
]
COLS = ["rank", "source_doc", "disease", "time", "score", "text"]


def ask(question, history, method, index, model, k, disease_f, time_f, rerank, compare, lang):
    history = history or []
    if not question or len(question.strip()) < 3:
        return history, pd.DataFrame(columns=COLS), "Please type a question.", ""
    body = {"question": question, "top_k": int(k), "method": method, "index": index, "model": model,
            "disease_filter": disease_f or None, "time_filter": time_f or None, "rerank": bool(rerank)}
    use_bn = lang.startswith("Auto") and bangla.is_bangla(question)
    try:
        r = requests.post(f"{API}/answer_bangla" if use_bn else f"{API}/answer", json=body, timeout=300)
        r.raise_for_status()
        res = r.json()
    except Exception as e:
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": f"Error: {e}. Is the backend running (run_backend.bat)?"}]
        return history, pd.DataFrame(columns=COLS), "", ""
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": res["answer"]}]
    df = pd.DataFrame(res["sources"])[COLS] if res["sources"] else pd.DataFrame(columns=COLS)
    info = (f"Retrieval: **{res['retrieval_ms']} ms** | LLM: {res['llm_model']} {res['llm_ms']} ms | "
            f"method={method}, index={index}, model={model}, k={k}" + (", cross-encoder" if rerank else ""))
    if res.get("lang") == "bn":
        info += (f"\n\n**Bangla flip** (translator {res['translate_model']}: question "
                 f"{res['translate_question_ms']} ms, answer {res['translate_answer_ms']} ms)  \n"
                 f"1. Question in English: *{res['question_en']}*  \n"
                 f"2. Pest names found in the Bangla question: {', '.join(res['pests_found']) or 'none'}  \n"
                 f"3. Search text: *{res['search_text']}*")
        if res.get("missing_in_bangla"):
            info += f"  \n⚠️ Not kept in the Bangla answer: {', '.join(res['missing_in_bangla'])}. Check the English answer."
        info += "\n\n<details><summary>English answer (before translation)</summary>\n\n" + \
            (res.get("answer_en") or "") + "\n\n</details>"
    llm_only = ""
    if compare:
        try:
            o = requests.post(f"{API}/answer_llm_only", json=body, timeout=180).json()
            llm_only = "### LLM-only answer (no retrieval)\n\n" + o["answer"]
        except Exception as e:
            llm_only = f"LLM-only call failed: {e}"
    return history, df, info, llm_only


def show_suggestions(text):
    """Autocomplete: after 2+ letters, show matching pests with their crop and usual time (from the records)."""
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
                "Time-aware RAG over 6,029 crop protection records. Every answer cites the record IDs "
                "shown in the table below.")
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(label="Chat", height=420)
            q = gr.Textbox(label="Your question / আপনার প্রশ্ন (English or বাংলা)", placeholder=EXAMPLES[0], lines=2)
            sugg = gr.Radio(choices=[], label="Suggestions (click one) / পরামর্শ", visible=False)
            sugg_map = gr.State({})
            with gr.Row():
                send = gr.Button("Ask", variant="primary")
                clear = gr.Button("Clear chat")
            gr.Examples(EXAMPLES, inputs=q)
        with gr.Column(scale=1):
            lang = gr.Radio(["Auto (Bangla question -> Bangla answer)", "English only"],
                            value="Auto (Bangla question -> Bangla answer)", label="Language")
            gr.Markdown("### Retrieval settings")
            method = gr.Dropdown(["time_aware", "vector", "hybrid", "bm25"], value="time_aware", label="Method")
            index = gr.Dropdown(["hnsw", "flat", "ivf", "ivfpq", "pq"], value="hnsw", label="FAISS index")
            model = gr.Dropdown(["minilm", "bge"], value="minilm", label="Embedding model")
            k = gr.Slider(1, 10, value=5, step=1, label="Top-k records")
            disease_f = gr.Textbox(label="Filter: pest/disease contains", placeholder="e.g. mite")
            time_f = gr.Textbox(label="Filter: time contains", placeholder="e.g. June")
            rerank = gr.Checkbox(label="Cross-encoder re-rank", value=False)
            compare = gr.Checkbox(label="Also show LLM-only answer", value=False)
    info = gr.Markdown()
    sources = gr.Dataframe(headers=COLS, label="Retrieved records (sources and similarity scores)", wrap=True)
    llm_only = gr.Markdown()
    inputs = [q, chat, method, index, model, k, disease_f, time_f, rerank, compare, lang]
    outputs = [chat, sources, info, llm_only]
    send.click(ask, inputs, outputs).then(lambda: "", None, q).then(hide_suggestions, None, sugg)
    q.submit(ask, inputs, outputs).then(lambda: "", None, q).then(hide_suggestions, None, sugg)
    q.input(show_suggestions, q, [sugg, sugg_map], show_progress="hidden", trigger_mode="always_last")
    sugg.select(pick_suggestion, [sugg, sugg_map], [q, sugg])
    clear.click(lambda: ([], pd.DataFrame(columns=COLS), "", ""), None, outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", 7860)))
