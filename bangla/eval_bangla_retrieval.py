"""Stage 1 evaluation: same knowledge base (TAQA English records), same gold records, questions in 2 languages.

Settings:
  A   English question -> time_aware (MiniLM)            our main method, the baseline
  B   English question -> BGE-M3 dense                   multilingual model, English input
  C   Bangla question  -> BGE-M3 dense                   multilingual model, Bangla input (cross-lingual)
  D   Bangla question  -> Qwen3-Embedding-0.6B dense     second multilingual model
  G   English question -> multilingual-E5-base dense     third multilingual model, English input
  H   Bangla question  -> multilingual-E5-base dense     third multilingual model, Bangla input
  E   Bangla question  -> time_aware (MiniLM)            English-only model, shows what breaks
  F   Bangla -> checker's back-translation -> time_aware (this text was also used for filtering: optimistic)
  F2  Bangla -> FRESH translation by gpt-oss-120b -> time_aware   (model not used in making or filtering)
Each setting is scored twice: on the questions that PASSED the checks, and on ALL questions (failed ones too).
Metrics as the paper (TARAG Table 3): Recall@1, Recall@10, Recall@20, nDCG@20, plus MRR. Exact Flat search.

Run:  .venv\\Scripts\\python bangla\\eval_bangla_retrieval.py          (uses eval/test_bangla_300.json)
Output: results/bangla_retrieval.json, results/bangla_retrieval_per_query.csv
"""
import json
import math
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import metrics
from pipeline.models import embed_queries
from pipeline.retriever import get_retriever

N = sys.argv[1] if len(sys.argv) > 1 else "300"
# name: (hf id, query prefix or prompt name, passage prefix)
MULTI = {"bge-m3": ("BAAI/bge-m3", "", ""),
         "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "PROMPT", ""),
         "me5": ("intfloat/multilingual-e5-base", "query: ", "passage: ")}
_models = {}


def ndcg20(got, rel):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(got[:20]) if d in rel)
    return dcg / sum(1 / math.log2(i + 2) for i in range(min(len(rel), 20)))


def score(lists, qs):
    rel = [q["gold"] for q in qs]
    m = metrics(lists, rel, ks=(1, 10, 20))
    out = {"R@1": m["R@1"], "R@10": m["R@10"], "R@20": m["R@20"], "MRR": m["MRR"],
           "nDCG@20": round(float(np.mean([ndcg20(g, r) for g, r in zip(lists, rel)])), 4)}
    out["R@1 by time category"] = {c: round(float(np.mean([bool(l) and l[0] in q["gold"] for l, q in zip(lists, qs)
                                                            if q["time_category"] == c] or [0])), 3)
                                   for c in (1, 2, 3, 4)}
    return out


def collapse(doc_of, I, k=20):
    out = []
    for row in I:
        seen = []
        for i in row:
            if i >= 0 and doc_of[i] not in seen:
                seen.append(doc_of[i])
            if len(seen) == k:
                break
        out.append(seen)
    return out


def load_model(name):
    if name not in _models:
        import torch
        from sentence_transformers import SentenceTransformer
        _models.clear()                                  # keep only one big model in memory (4 GB card)
        m = SentenceTransformer(MULTI[name][0], device="cuda" if torch.cuda.is_available() else "cpu")
        m.max_seq_length = 256
        _models[name] = m
    return _models[name]


def corpus_emb(name, chunks):
    f = C.ARTIFACTS / f"emb_{name}_120.npy"
    if f.exists():
        return np.load(f)
    print(f"   making {f.name} once (encodes all {len(chunks)} chunks, about 5-15 minutes)...", flush=True)
    emb = load_model(name).encode([MULTI[name][2] + t for t in chunks.text], batch_size=16,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=True).astype("float32")
    np.save(f, emb)
    return emb


def dense(name, texts, chunks):
    emb = corpus_emb(name, chunks)
    _, qpre, _ = MULTI[name]
    model = load_model(name)
    if qpre == "PROMPT":
        qv = model.encode(texts, prompt_name="query", batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    else:
        qv = model.encode([qpre + t for t in texts], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)
    _, I = idx.search(qv.astype("float32"), 200)
    return collapse(chunks.source_doc.to_numpy(), I)


def time_aware(texts):
    r = get_retriever("minilm")
    qv = embed_queries("minilm", texts)
    return [[h["source_doc"] for h in r.search(t, k=20, method="time_aware", index="flat", qv=qv[i:i + 1])[0]]
            for i, t in enumerate(texts)]


def main():
    f = C.ROOT / "eval" / f"test_bangla_{N}.json"
    if not f.exists():
        print(f"\n{f.name} is not made yet. First run 8_make_bangla_queries.bat and let it finish.")
        return
    rows = json.loads(f.read_text(encoding="utf-8"))
    fresh_f = C.ROOT / "eval" / f"test_bangla_{N}_fresh_en.json"
    fresh = json.loads(fresh_f.read_text(encoding="utf-8")) if fresh_f.exists() else {}
    passed = [i for i, r in enumerate(rows) if r["passed"]]
    print(f"Questions: {len(rows)}, passed checks: {len(passed)}")
    chunks = pd.read_parquet(C.PROCESSED / f"chunks_{C.FINAL_CHUNK}.parquet")
    en = [r["query_en"] for r in rows]
    bn = [r["query_bn"] for r in rows]

    settings = {
        "A  English -> time_aware (MiniLM)": lambda: time_aware(en),
        "B  English -> BGE-M3 dense": lambda: dense("bge-m3", en, chunks),
        "C  Bangla  -> BGE-M3 dense": lambda: dense("bge-m3", bn, chunks),
        "D  Bangla  -> Qwen3-Emb-0.6B dense": lambda: dense("qwen3-0.6b", bn, chunks),
        "G  English -> multilingual-E5 dense": lambda: dense("me5", en, chunks),
        "H  Bangla  -> multilingual-E5 dense": lambda: dense("me5", bn, chunks),
        "E  Bangla  -> time_aware (MiniLM, English-only)": lambda: time_aware(bn),
        "F  Bangla  -> checker back-translation -> time_aware": lambda: time_aware([r["query_bn_to_en"] for r in rows]),
    }
    if all(fresh.get(r["qid"]) for r in rows):
        settings["F2 Bangla  -> fresh gpt-oss-120b translation -> time_aware"] = \
            lambda: time_aware([fresh[r["qid"]] for r in rows])
    else:
        print("NOTE: fresh translations not complete, F2 is skipped (run bangla/translate_fresh.py first).")

    res = {"questions_total": len(rows), "questions_passed": len(passed), "passed": {}, "all": {}}
    per_q = pd.DataFrame({"qid": [r["qid"] for r in rows], "passed": [r["passed"] for r in rows],
                          "time_category": [r["time_category"] for r in rows]})
    for name, run in settings.items():
        print("running", name, "...", flush=True)
        lists = run()
        res["passed"][name] = score([lists[i] for i in passed], [rows[i] for i in passed])
        res["all"][name] = score(lists, rows)
        per_q[name.split()[0]] = [next((k + 1 for k, d in enumerate(l) if d in r["gold"]), None)
                                  for l, r in zip(lists, rows)]
        print("   passed:", {k: v for k, v in res["passed"][name].items() if k != "R@1 by time category"}, flush=True)
    (C.RESULTS / "bangla_retrieval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    per_q.to_csv(C.RESULTS / "bangla_retrieval_per_query.csv", index=False)
    for part, title in (("passed", f"PASSED questions ({len(passed)})"), ("all", f"ALL questions ({len(rows)})")):
        print(f"\n===== {title} =====")
        print(pd.DataFrame(res[part]).T.drop(columns="R@1 by time category").to_string())
    print("\nSaved results/bangla_retrieval.json and results/bangla_retrieval_per_query.csv")


if __name__ == "__main__":
    main()
