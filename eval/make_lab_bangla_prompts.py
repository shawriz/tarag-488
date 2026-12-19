"""Builds lab/lab_prompts_bangla.json: generation test on BanglaTAQA (9 Dec lab run, 14B).

Questions: the 124 BanglaTAQA-300 questions that PASSED the automatic translation checks AND whose
gold record has a pesticide (so F1@10 can be scored). Knowledge base = the same English TAQA records.

  en_ours     : English question, our time-aware retrieval (top-10)                 baseline
  bn_ours     : Bangla question, the SAME 10 records as en_ours                      language effect only
                (= translate-then-retrieve with a perfect translation, an upper bound)
  bn_bge_m3   : Bangla question, records found with the Bangla question by BGE-M3   no translation at all
                (multilingual dense search, top-10)
Bangla questions get one extra rule: answer in Bangla, but copy pesticide names, % and dilutions
exactly as in the records (so the English F1 matcher can still score them).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
import faiss
import numpy as np
import pandas as pd
from eval.f1_pesticide import items
from pipeline import rag as R
from pipeline.retriever import get_retriever

BANGLA_RULE = ("\n9. The question is in Bangla. Write the answer in Bangla, but copy pesticide names, "
               "percentages and dilution numbers exactly as they are written in the records.")


def messages(question, hits, bangla):
    system = R.RAG_SYSTEM_PROMPT + (BANGLA_RULE if bangla else "")
    user = R.RAG_USER_TEMPLATE.format(question=question, context=R.format_context(hits))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main():
    from sentence_transformers import SentenceTransformer
    docs = pd.read_parquet(C.PROCESSED / "documents.parquet").set_index("doc")
    rows = json.loads((ROOT / "eval" / "test_bangla_300.json").read_text(encoding="utf-8"))
    qs = [q for q in rows if q["passed"] and
          items(" ".join(docs.loc[g, "answer"] for g in q["gold"] if g in docs.index))]
    print("questions:", len(qs))
    r = get_retriever("minilm")

    emb = np.load(C.ARTIFACTS / "emb_bge-m3_120.npy")
    idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)
    m3 = SentenceTransformer("BAAI/bge-m3", device="cpu")
    qv = m3.encode([q["query_bn"] for q in qs], batch_size=16, normalize_embeddings=True,
                   convert_to_numpy=True).astype("float32")
    D, I = idx.search(qv, 200)

    out = []
    for n, q in enumerate(qs):
        base = {"id": q["qid"], "gold": q["gold"], "time_category": q["time_category"]}
        en_hits, _ = r.search(q["query_en"], k=10, method="time_aware", index="hnsw")
        m3_hits = [r._record(int(i), float(s), rank + 1) for rank, (i, s) in enumerate(r._collapse(I[n], D[n], 10))]
        for method, question, hits, bangla in (("en_ours", q["query_en"], en_hits, False),
                                               ("bn_ours", q["query_bn"], en_hits, True),
                                               ("bn_bge_m3", q["query_bn"], m3_hits, True)):
            ids = [h["source_doc"] for h in hits]
            out.append({**base, "method": method, "retrieved": ids,
                        "correct_in_top10": any(g in ids for g in q["gold"]),
                        "messages": messages(question, hits, bangla)})
    (ROOT / "lab" / "lab_prompts_bangla.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in ("en_ours", "bn_bge_m3"):
        ps = [p for p in out if p["method"] == m]
        print(f"{m:10s} gold at rank 1: {sum(p['retrieved'][0] in p['gold'] for p in ps) / len(ps):.3f}  "
              f"in top-10: {sum(p['correct_in_top10'] for p in ps) / len(ps):.3f}")
    print("prompts:", len(out))


if __name__ == "__main__":
    main()
