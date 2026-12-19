"""Retrieval quality (brief section 3.7): precision@k, recall@k, MRR at record level.

Compares: 2 embedding models x {vector, bm25, hybrid, time_aware}, the cross-encoder re-ranker,
and the two chunk sizes (80 vs 120 words). Index for vector search: HNSW (final choice).

Run:  python eval/eval_retrieval.py
Output: results/retrieval_test2000.json, results/retrieval_hand30.json,
        results/chunk_size.json, results/hand30_per_query.csv
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import load_set, metrics, query_vectors
from pipeline.retriever import get_retriever

METHODS = ["vector", "bm25", "hybrid", "time_aware"]


def ranked(r, qs, qv, method, index="hnsw", rerank=False, k=10):
    out = []
    for i, q in enumerate(qs):
        hits, _ = r.search(q["query"], k=k, method=method, index=index, rerank=rerank, qv=qv[i:i + 1])
        out.append([h["source_doc"] for h in hits])
    return out


def main():
    sets = {"test2000": load_set("test_2000.json"), "hand30": load_set("test_queries_30.json")}
    results = {name: {} for name in sets}
    per_query = {}
    for model in ("minilm", "bge"):
        r = get_retriever(model)
        for name, qs in sets.items():
            fname = "test_2000.json" if name == "test2000" else "test_queries_30.json"
            qv = query_vectors(fname, model, qs)
            rel = [q["relevant"] for q in qs]
            for m in METHODS:
                if m == "bm25" and model == "bge":
                    continue                      # BM25 does not use embeddings
                lists = ranked(r, qs, qv, m)
                key = "bm25" if m == "bm25" else f"{m} ({model})"
                results[name][key] = metrics(lists, rel)
                if name == "hand30":
                    per_query[key] = lists
                print(name, key, results[name][key]["MRR"], results[name][key]["Hit@5"])
            # cross-encoder re-ranker (bonus): first 500 test questions + all 30
            sub = qs[:500] if name == "test2000" else qs
            for m in ("vector", "time_aware"):
                base = metrics(ranked(r, sub, qv, m), [q["relevant"] for q in sub])
                rr = metrics(ranked(r, sub, qv, m, rerank=True), [q["relevant"] for q in sub])
                results[name][f"{m} ({model}) on {len(sub)} q"] = base
                results[name][f"{m} ({model}) + cross-encoder on {len(sub)} q"] = rr
                print(name, m, model, "rerank", base["MRR"], "->", rr["MRR"])

    # chunk size: 80 vs 120 words (MiniLM, exact Flat search, vector method)
    chunk = {}
    test = sets["test2000"]
    for size in ("80", "120"):
        r = get_retriever("minilm", size)
        qv = query_vectors("test_2000.json", "minilm", test)
        chunk[size] = metrics(ranked(r, test, qv, "vector", index="flat"), [q["relevant"] for q in test])
        chunk[size]["chunks"] = len(r.chunks)
        print("chunk", size, chunk[size]["MRR"])

    (C.RESULTS / "retrieval_test2000.json").write_text(json.dumps(results["test2000"], indent=1))
    (C.RESULTS / "retrieval_hand30.json").write_text(json.dumps(results["hand30"], indent=1))
    (C.RESULTS / "chunk_size.json").write_text(json.dumps(chunk, indent=1))
    with open(C.RESULTS / "hand30_per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(per_query)
        w.writerow(["id", "query", "relevant"] + [f"rank in {k}" for k in keys])
        for i, q in enumerate(sets["hand30"]):
            row = [q["id"], q["query"], " ".join(q["relevant"])]
            for k in keys:
                got = per_query[k][i]
                row.append(next((j + 1 for j, d in enumerate(got) if d in q["relevant"]), "miss"))
            w.writerow(row)


if __name__ == "__main__":
    main()
