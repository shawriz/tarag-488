"""v2 step 4a (PC): generation prompts for Kaggle, same logic as eval/make_lab_big_prompts.py.

Same question ids as the v1 lab run (eval/lab_4h_subset_ids.json): 80 English questions (20 per time category)
x naive_rag / time_aware / tarag_official, plus direct on the same 40 ids as before. Same prompt templates
(pipeline/rag.py), same top-10 records; only the question text and the records are v2.
  naive_rag      : FAISS vector search (MiniLM, HNSW), top-10       (v2 index)
  time_aware     : time-aware hybrid, top-10                         (v2 index, v1 weights)
  tarag_official : official TARAG retrieval, top-10                  (results_v2/official_retrieval_lab_big_160_v2.json)
  direct         : no records
Output: results_v2/lab_prompts_v2.json and kaggle_v2/v2-generation-input.zip (upload this to Kaggle)
Run:  python v2/s4_make_prompts_v2.py
"""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import DATA_V2, KAGGLE_V2, RES_V2, ROOT, read_json, use_v2_paths, write_json

C = use_v2_paths()
import pandas as pd                                    # noqa: E402
from pipeline import rag as R                          # noqa: E402
from pipeline import retriever as RT                   # noqa: E402
RT.TA_WEIGHTS_FILE = ROOT / "results" / "time_aware_weights.json"


def rag_messages(question, hits):
    user = R.RAG_USER_TEMPLATE.format(question=question, context=R.format_context(hits))
    return [{"role": "system", "content": R.RAG_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def main():
    ids = read_json(ROOT / "eval" / "lab_4h_subset_ids.json")
    rag_ids, direct_ids = set(ids["en_zh_ids"]), set(ids["direct_ids"])
    qs = [q for q in read_json(DATA_V2 / "lab_big_160_v2.json") if q["id"] in rag_ids | direct_ids]
    off = {o["id"]: o for o in read_json(RES_V2 / "official_retrieval_lab_big_160_v2.json")}
    docs = pd.read_parquet(C.PROCESSED / "documents.parquet").set_index("doc")
    r = RT.Retriever("minilm")
    rag, direct = [], []
    for q in qs:
        base = {"id": q["id"], "gold": q["gold"], "time_category": q["time_category"], "data_version": "v2"}
        if q["id"] in rag_ids:
            for method, ret_method in (("naive_rag", "vector"), ("time_aware", "time_aware")):
                hits, _ = r.search(q["query"], k=10, method=ret_method, index="hnsw")
                got = [h["source_doc"] for h in hits]
                rag.append({**base, "method": method, "retrieved": got,
                            "correct_in_top10": any(g in got for g in q["gold"]),
                            "messages": rag_messages(q["query"], hits)})
            o = off[q["id"]]
            hits = [{"source_doc": d, "score": s, "disease": docs.loc[d, "disease"], "time": docs.loc[d, "time"],
                     "text": docs.loc[d, "answer"]} for d, s in zip(o["retrieved"], o["stage_score"])]
            rag.append({**base, "method": "tarag_official", "retrieved": o["retrieved"], "parsed": o["parsed"],
                        "correct_in_top10": any(g in o["retrieved"] for g in q["gold"]),
                        "messages": rag_messages(q["query"], hits)})
        if q["id"] in direct_ids:
            direct.append({**base, "method": "direct", "retrieved": [], "correct_in_top10": None,
                           "messages": [{"role": "system", "content": R.LLM_ONLY_SYSTEM_PROMPT},
                                        {"role": "user", "content": q["query"]}]})
    out = rag + direct
    write_json(RES_V2 / "lab_prompts_v2.json", out)
    for m in ("naive_rag", "time_aware", "tarag_official"):
        rows = [p for p in rag if p["method"] == m]
        r1 = sum(bool(p["retrieved"]) and p["retrieved"][0] in p["gold"] for p in rows) / len(rows)
        r10 = sum(p["correct_in_top10"] for p in rows) / len(rows)
        print(f"{m:20s} {len(rows)} prompts | gold at rank 1: {r1:.3f}   gold in top-10: {r10:.3f}")
    print("direct", len(direct), "| total prompts:", len(out), "-> x 3 models =", 3 * len(out), "answers")
    z = KAGGLE_V2 / "v2-generation-input.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(RES_V2 / "lab_prompts_v2.json", "lab_prompts_v2.json")
        f.write(KAGGLE_V2 / "kaggle_run_v2.py", "kaggle_run_v2.py")
    print("Upload this file to Kaggle as a dataset:", z)


if __name__ == "__main__":
    main()
