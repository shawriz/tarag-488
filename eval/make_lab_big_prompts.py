"""Builds lab/lab_prompts_big.json for the big lab run (9 Dec): 160 test questions
(40 per time category, gold record has a pesticide), 4 methods, same prompt templates as the 8 Dec run.

  naive_rag      : our FAISS vector search (MiniLM, HNSW), top-10 records   = paper's "Naive RAG"
  time_aware     : our time-aware hybrid retrieval, top-10 records          = our method
  tarag_official : official TARAG retrieval code (BM25 top-100 -> BGE-M3 time re-rank), top-10
  direct         : no records (LLM only)                                     = paper's "Direct prompt"
Needs results/official_retrieval_lab_big_160.json (official_tarag/run_official_retrieval.py).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
import pandas as pd
from pipeline import rag as R
from pipeline.retriever import get_retriever

SET = "lab_big_160"


def rag_messages(question, hits):
    user = R.RAG_USER_TEMPLATE.format(question=question, context=R.format_context(hits))
    return [{"role": "system", "content": R.RAG_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def main():
    qs = json.loads((ROOT / "eval" / f"{SET}.json").read_text(encoding="utf-8"))
    off = {o["id"]: o for o in json.loads((C.RESULTS / f"official_retrieval_{SET}.json").read_text(encoding="utf-8"))}
    docs = pd.read_parquet(C.PROCESSED / "documents.parquet").set_index("doc")
    r = get_retriever("minilm")
    rag, direct = [], []
    for q in qs:
        base = {"id": q["id"], "gold": q["gold"], "time_category": q["time_category"]}
        for method, ret_method in (("naive_rag", "vector"), ("time_aware", "time_aware")):
            hits, _ = r.search(q["query"], k=10, method=ret_method, index="hnsw")
            ids = [h["source_doc"] for h in hits]
            rag.append({**base, "method": method, "retrieved": ids,
                        "correct_in_top10": any(g in ids for g in q["gold"]),
                        "messages": rag_messages(q["query"], hits)})
        o = off[q["id"]]
        hits = [{"source_doc": d, "score": s, "disease": docs.loc[d, "disease"], "time": docs.loc[d, "time"],
                 "text": docs.loc[d, "answer"]} for d, s in zip(o["retrieved"], o["stage_score"])]
        rag.append({**base, "method": "tarag_official", "retrieved": o["retrieved"], "parsed": o["parsed"],
                    "correct_in_top10": any(g in o["retrieved"] for g in q["gold"]),
                    "messages": rag_messages(q["query"], hits)})
        direct.append({**base, "method": "direct", "retrieved": [], "correct_in_top10": None,
                       "messages": [{"role": "system", "content": R.LLM_ONLY_SYSTEM_PROMPT},
                                    {"role": "user", "content": q["query"]}]})
    out = rag + direct          # RAG prompts first, direct last
    (ROOT / "lab" / "lab_prompts_big.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in ("naive_rag", "time_aware", "tarag_official"):
        rows = [p for p in rag if p["method"] == m]
        r1 = sum(p["retrieved"][:1] and p["retrieved"][0] in p["gold"] for p in rows) / len(rows)
        r10 = sum(p["correct_in_top10"] for p in rows) / len(rows)
        print(f"{m:15s} gold at rank 1: {r1:.3f}   gold in top-10: {r10:.3f}")
    print("prompts:", len(out))


if __name__ == "__main__":
    main()
