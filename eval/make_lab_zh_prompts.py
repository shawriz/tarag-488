"""Builds lab/lab_prompts_zh.json: the SAME 160 questions as lab_prompts_big.json, but in the
original Chinese of TAQA (the paper's own language): Chinese questions over the Chinese records
(docs.zh.json; the English TAQA is a Google/Microsoft machine translation of it).

  zh_naive     : BGE-M3 dense search over the Chinese records, top-10      = paper's "Naive RAG"
  zh_official  : official TARAG retrieval code on Chinese, top-10          = paper's TARAG
                 (official_tarag/run_official_retrieval.py eval/lab_big_160_zh.json zh)
Our time-aware method is not in this part: it is built for English (MiniLM, English word tokens).
Chinese prompts add one rule: answer in Chinese, copy pesticide names, % and dilutions exactly.
Needs artifacts/emb_bge-m3_zh_records.npy (BGE-M3, "disease\\ntime\\nanswer" per record, max 512 tokens).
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
from pipeline import rag as R

ZH_RULE = ("\n9. The question and the records are in Chinese. Write the answer in Chinese, and copy pesticide "
           "names, percentages and dilution numbers exactly as they are written in the records.")


def messages(question, hits):
    user = R.RAG_USER_TEMPLATE.format(question=question, context=R.format_context(hits))
    return [{"role": "system", "content": R.RAG_SYSTEM_PROMPT + ZH_RULE}, {"role": "user", "content": user}]


def main():
    from sentence_transformers import SentenceTransformer
    qs = json.loads((ROOT / "eval" / "lab_big_160_zh.json").read_text(encoding="utf-8"))
    ids = pd.read_parquet(C.PROCESSED / "documents.parquet").doc.tolist()
    zh = {d["doc"]: d for d in json.loads((C.RAW / "docs.zh.json").read_text(encoding="utf-8"))}
    off = {o["id"]: o for o in json.loads((C.RESULTS / "official_retrieval_lab_big_160_zh.json").read_text(encoding="utf-8"))}

    emb = np.load(C.ARTIFACTS / "emb_bge-m3_zh_records.npy")
    idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)
    m3 = SentenceTransformer(str(ROOT / "models" / "bge-m3"), device="cpu")
    qv = m3.encode([q["query_zh"] for q in qs], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    D, I = idx.search(qv.astype("float32"), 10)

    def hit(doc, score):
        d = zh[doc]
        return {"source_doc": doc, "score": round(float(score), 4), "disease": d["disease"], "time": d["time"],
                "text": d["answer"]}

    out = []
    for n, q in enumerate(qs):
        base = {"id": q["id"], "gold": q["gold"], "time_category": q["time_category"]}
        naive = [hit(ids[i], s) for i, s in zip(I[n], D[n])]
        o = off[q["id"]]
        official = [hit(d, s) for d, s in zip(o["retrieved"], o["stage_score"])]
        for method, hits in (("zh_naive", naive), ("zh_official", official)):
            got = [h["source_doc"] for h in hits]
            out.append({**base, "method": method, "retrieved": got, "correct_in_top10": any(g in got for g in q["gold"]),
                        **({"parsed": o["parsed"]} if method == "zh_official" else {}),
                        "messages": messages(q["query_zh"], hits)})
    (ROOT / "lab" / "lab_prompts_zh.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in ("zh_naive", "zh_official"):
        ps = [p for p in out if p["method"] == m]
        print(f"{m:12s} gold at rank 1: {sum(p['retrieved'][0] in p['gold'] for p in ps) / len(ps):.3f}  "
              f"in top-10: {sum(p['correct_in_top10'] for p in ps) / len(ps):.3f}")
    print("prompts:", len(out))


if __name__ == "__main__":
    main()
