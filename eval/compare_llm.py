"""RAG vs LLM-only on 20 questions (brief section 3.7). Needs the Groq key in .env.

Questions: H01-H20 from the hand-labelled set (eval/test_queries_30.json), so we know the
correct record and the reference answer for each.
RAG setting: time_aware retrieval, MiniLM, HNSW, k = 5.

Run:  python eval/compare_llm.py      (about 2-4 minutes)
Output: results/llm_comparison.json  and  results/llm_scoring_sheet.csv
        (the CSV has empty 1-5 score columns for correctness, groundedness, relevance)
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import load_set
from pipeline import rag
from pipeline.retriever import get_retriever

N = 20


def main():
    qs = load_set("test_queries_30.json")[:N]
    r = get_retriever("minilm")
    out = []
    print(f"Model: {C.LLM_MODEL}  |  {N} questions, 2 answers each")
    for i, q in enumerate(qs, 1):
        hits, _ = r.search(q["query"], k=5, method="time_aware", index="hnsw")
        rag_text = rag.rag_answer(q["query"], hits)
        time.sleep(2)
        llm_text = rag.llm_only_answer(q["query"])
        time.sleep(2)
        ids = [h["source_doc"] for h in hits]
        out.append({"id": q["id"], "query": q["query"], "relevant": q["relevant"],
                    "reference_answer": q["reference_answer"], "retrieved": ids,
                    "correct_record_retrieved": bool(set(ids) & set(q["relevant"])),
                    "context": rag.format_context(hits), "rag_answer": rag_text, "llm_only_answer": llm_text})
        print(f"[{i}/{N}] {q['id']} correct record in top-5: {out[-1]['correct_record_retrieved']}")
    meta = {"llm_model": C.LLM_MODEL, "base_url": C.LLM_BASE_URL, "temperature": C.LLM_TEMPERATURE,
            "retrieval": "time_aware, minilm, hnsw, k=5", "date": time.strftime("%Y-%m-%d %H:%M")}
    (C.RESULTS / "llm_comparison.json").write_text(json.dumps({"meta": meta, "items": out}, indent=1,
                                                              ensure_ascii=False), encoding="utf-8")
    with open(C.RESULTS / "llm_scoring_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "query", "reference_answer", "rag_answer", "llm_only_answer",
                    "rag_correctness", "rag_groundedness", "rag_relevance",
                    "llm_correctness", "llm_groundedness", "llm_relevance", "notes"])
        for o in out:
            w.writerow([o["id"], o["query"], o["reference_answer"], o["rag_answer"], o["llm_only_answer"],
                        "", "", "", "", "", "", ""])
    print("\nDone. Saved results/llm_comparison.json and results/llm_scoring_sheet.csv")


if __name__ == "__main__":
    main()
