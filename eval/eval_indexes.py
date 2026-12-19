"""FAISS index comparison (brief section 3.4).

For each index: build time, size on disk, latency per query (one query at a time, 1 thread),
recall@10 against exact search (Flat), and record-level MRR / Hit@5 on held-out questions.
Also sweeps the key parameters: IVF nprobe, HNSW efSearch, PQ code size (m).

Run:  python eval/eval_indexes.py
Output: results/index_comparison.json, results/index_tuning.json
"""
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import load_set, metrics, query_vectors
from pipeline.retriever import get_retriever, set_search_params

faiss.omp_set_num_threads(1)
N_Q = 1000          # questions used for timing and recall-vs-Flat
K = 10


def run(idx, qv):
    lat = []
    I = np.zeros((len(qv), 200), dtype=np.int64)
    idx.search(qv[:20], 200)                    # warm-up
    for i in range(len(qv)):
        t = time.perf_counter()
        _, I[i:i + 1] = idx.search(qv[i:i + 1], 200)
        lat.append((time.perf_counter() - t) * 1000)
    return I, float(np.mean(lat)), float(np.percentile(lat, 95))


def doc_lists(r, I, k=10):
    out = []
    for row in I:
        seen = []
        for i in row:
            if i >= 0 and r.doc_of[i] not in seen:
                seen.append(r.doc_of[i])
            if len(seen) == k:
                break
        out.append(seen)
    return out


def recall_vs_flat(I, F, k=K):
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(I, F)]))


def evaluate(model):
    r = get_retriever(model)
    test = load_set("test_2000.json")
    qv = query_vectors("test_2000.json", model, test)[:N_Q]
    rel = [q["relevant"] for q in test[:N_Q]]
    build = json.loads((C.RESULTS / "index_build.json").read_text())
    F, _, _ = run(r.index("flat"), qv)
    rows = {}
    for kind in C.INDEX_TYPES:
        idx = r.index(kind)
        I, mean, p95 = run(idx, qv)
        m = metrics(doc_lists(r, I), rel)
        b = build[f"{model}_120_{kind}"]
        rows[kind] = {"build_s": b["build_seconds"], "size_mb": b["size_mb"], "latency_ms": round(mean, 3),
                      "p95_ms": round(p95, 3), "recall@10_vs_flat": round(recall_vs_flat(I, F), 4),
                      "Hit@5": m["Hit@5"], "MRR": m["MRR"]}
        print(model, kind, rows[kind])
    return r, qv, rel, F, rows


def tuning(r, qv, rel, F):
    out = {"ivf_nprobe": [], "hnsw_efSearch": [], "pq_m": [], "ivfpq_nprobe": []}
    for kind, key, values in [("ivf", "ivf_nprobe", [1, 2, 4, 8, 16, 32, 80]),
                              ("ivfpq", "ivfpq_nprobe", [4, 8, 16, 32, 80]),
                              ("hnsw", "hnsw_efSearch", [8, 16, 32, 64, 128, 256])]:
        idx = r.index(kind)
        for v in values:
            set_search_params(idx, kind, nprobe=v, ef=v)
            I, mean, _ = run(idx, qv)
            out[key].append({"value": v, "latency_ms": round(mean, 3),
                             "recall@10_vs_flat": round(recall_vs_flat(I, F), 4),
                             "MRR": metrics(doc_lists(r, I), rel)["MRR"]})
            print(key, out[key][-1])
        set_search_params(idx, kind)
    for m in (24, 48, 96):                          # PQ code size: m sub-vectors x 7 bits
        idx = faiss.IndexPQ(r.emb.shape[1], m, C.PQ_BITS, faiss.METRIC_INNER_PRODUCT)
        t = time.perf_counter(); idx.train(r.emb); idx.add(r.emb); bs = time.perf_counter() - t
        I, mean, _ = run(idx, qv)
        out["pq_m"].append({"value": m, "bytes_per_vector": round(m * C.PQ_BITS / 8, 1),
                            "size_mb": round(len(faiss.serialize_index(idx)) / 2**20, 2),
                            "build_s": round(bs, 2), "latency_ms": round(mean, 3),
                            "recall@10_vs_flat": round(recall_vs_flat(I, F), 4),
                            "MRR": metrics(doc_lists(r, I), rel)["MRR"]})
        print("pq_m", out["pq_m"][-1])
    return out


if __name__ == "__main__":
    res = {}
    for model in ("minilm", "bge"):
        r, qv, rel, F, rows = evaluate(model)
        res[model] = rows
        if model == "minilm":
            tune = tuning(r, qv, rel, F)
    (C.RESULTS / "index_comparison.json").write_text(json.dumps(res, indent=1))
    (C.RESULTS / "index_tuning.json").write_text(json.dumps(tune, indent=1))
