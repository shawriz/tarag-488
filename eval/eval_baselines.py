"""Paper-style retrieval baselines (TARAG Table 3): dense retrievers the paper compared, on OUR data.

Models: Contriever, E5, BGE-M3 and Qwen3-Embedding-0.6B (paper rows), plus our MiniLM / BGE-small,
BM25 and time_aware, all with exact Flat search. Metrics as the paper: Recall@1, Recall@10,
Recall@20, nDCG@20 (binary relevance), plus MRR.

Run:  python eval/eval_baselines.py        (slow on CPU: ~1 hour; fast on a GPU)
Output: results/baselines_test2000.json, artifacts/emb_<model>_120.npy
"""
import json
import math
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import load_set, metrics, query_vectors
from pipeline.retriever import get_retriever

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
BATCH = 16 if DEVICE == "cuda" else 32      # 16 keeps a 4 GB card (GTX 1050 Ti) safe
print("Running on:", DEVICE, __import__("torch").cuda.get_device_name(0) if DEVICE == "cuda" else "")
# name: (hf id, query prefix or prompt_name, passage prefix, pooling note)
MODELS = {
    "contriever": ("facebook/contriever", "", ""),
    "e5": ("intfloat/e5-base-v2", "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "PROMPT", ""),
}


def load(hf):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(hf, device=DEVICE)
    m.max_seq_length = 256
    return m


def ndcg_at(got, rel, k=20):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(got[:k]) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg


def score(lists, qs):
    rel = [q["relevant"] for q in qs]
    m = metrics(lists, rel, ks=(1, 5, 10, 20))
    out = {"R@1": m["R@1"], "R@10": m["R@10"], "R@20": m["R@20"], "MRR": m["MRR"],
           "nDCG@20": round(float(np.mean([ndcg_at(g, r) for g, r in zip(lists, rel)])), 4)}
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


def main():
    test = load_set("test_2000.json")
    chunks = pd.read_parquet(C.PROCESSED / f"chunks_{C.FINAL_CHUNK}.parquet")
    doc_of = chunks.source_doc.to_numpy()
    res_file = C.RESULTS / "baselines_test2000.json"
    res = json.loads(res_file.read_text()) if res_file.exists() else {}
    for name, (hf, qpre, ppre) in MODELS.items():
        if name in res:
            print("done already:", name); continue
        t = time.perf_counter()
        f = C.ARTIFACTS / f"emb_{name}_120.npy"
        model = load(hf)
        if f.exists():
            emb = np.load(f)
        else:
            emb = model.encode([ppre + x for x in chunks.text], batch_size=BATCH, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=True).astype("float32")
            np.save(f, emb)
        qtext = [q["query"] for q in test]
        if qpre == "PROMPT":
            qv = model.encode(qtext, prompt_name="query", batch_size=32, normalize_embeddings=True,
                              convert_to_numpy=True).astype("float32")
        else:
            qv = model.encode([qpre + x for x in qtext], batch_size=32, normalize_embeddings=True,
                              convert_to_numpy=True).astype("float32")
        idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb)
        _, I = idx.search(qv, 200)
        res[name] = {**score(collapse(doc_of, I), test), "model": hf, "dim": int(emb.shape[1]),
                     "seconds": round(time.perf_counter() - t)}
        print(name, res[name], flush=True)
        res_file.write_text(json.dumps(res, indent=1))
    # our methods with the same metrics
    for model in ("minilm", "bge"):
        r = get_retriever(model)
        qv = query_vectors("test_2000.json", model, test)
        for method in (["vector", "bm25", "hybrid", "time_aware"] if model == "minilm" else ["vector", "time_aware"]):
            key = "bm25" if method == "bm25" else f"{method} ({model})"
            lists = [[h["source_doc"] for h in r.search(q["query"], k=20, method=method, index="flat",
                                                        qv=qv[i:i + 1])[0]] for i, q in enumerate(test)]
            res[key] = score(lists, test)
            print(key, res[key], flush=True)
    res_file.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
