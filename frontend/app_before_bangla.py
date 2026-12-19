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

API = C.BACKEND_URL
EXAMPLES = [
    "During the initial outbreak period of mites, is hawthorn leaf mite likely to get sick? What should I do in advance?",
    "How can banana crown rot be managed after harvesting?",
    "It's mid-June. How should rice bug be managed to prevent occurrence?",
    "In winter, what management practices should be followed to prevent side-feeding mites?",
]
COLS = ["rank", "source_doc", "disease", "time", "score", "text"]


def ask(question, history, method, index, model, k, disease_f, time_f, rerank, compare):
    history = history or []
    if not question or len(question.strip()) < 3:
        return history, pd.DataFrame(columns=COLS), "Please type a question.", ""
    body = {"question": question, "top_k": int(k), "method": method, "index": index, "model": model,
            "disease_filter": disease_f or None, "time_filter": time_f or None, "rerank": bool(rerank)}
    try:
        r = requests.post(f"{API}/answer", json=body, timeout=180)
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
    llm_only = ""
    if compare:
        try:
            o = requests.post(f"{API}/answer_llm_only", json=body, timeout=180).json()
            llm_only = "### LLM-only answer (no retrieval)\n\n" + o["answer"]
        except Exception as e:
            llm_only = f"LLM-only call failed: {e}"
    return history, df, info, llm_only


with gr.Blocks(title="TARAG-488 Crop Pest and Disease Assistant") as demo:
    gr.Markdown("# Crop Pest and Disease Assistant (TARAG-488)\n"
                "Time-aware RAG over 6,029 crop protection records. Every answer cites the record IDs "
                "shown in the table below.")
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(label="Chat", height=420)
            q = gr.Textbox(label="Your question", placeholder=EXAMPLES[0], lines=2)
            with gr.Row():
                send = gr.Button("Ask", variant="primary")
                clear = gr.Button("Clear chat")
            gr.Examples(EXAMPLES, inputs=q)
        with gr.Column(scale=1):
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
    inputs = [q, chat, method, index, model, k, disease_f, time_f, rerank, compare]
    outputs = [chat, sources, info, llm_only]
    send.click(ask, inputs, outputs).then(lambda: "", None, q)
    q.submit(ask, inputs, outputs).then(lambda: "", None, q)
    clear.click(lambda: ([], pd.DataFrame(columns=COLS), "", ""), None, outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", 7860)))
