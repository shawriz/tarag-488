"""Shared helpers for evaluation: question sets, cached query vectors, metrics."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.models import embed_queries

EVAL = Path(__file__).parent
CACHE = C.ARTIFACTS / "query_cache"


def load_set(name):
    data = json.loads((EVAL / name).read_text(encoding="utf-8"))
    for q in data:
        q.setdefault("relevant", q.get("gold"))
    return data


def query_vectors(name, model, queries):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{Path(name).stem}_{model}.npy"
    if f.exists():
        v = np.load(f)
        if len(v) == len(queries):
            return v
    v = embed_queries(model, [q["query"] for q in queries])
    np.save(f, v)
    return v


def metrics(ranked_lists, relevant_lists, ks=(1, 3, 5, 10)):
    """precision@k, recall@k, hit@k and MRR at record level."""
    out = {}
    for k in ks:
        p, r, h = [], [], []
        for got, rel in zip(ranked_lists, relevant_lists):
            top = got[:k]
            n = len(set(top) & set(rel))
            p.append(n / k)
            r.append(n / len(rel))
            h.append(1.0 if n else 0.0)
        out[f"P@{k}"] = round(float(np.mean(p)), 4)
        out[f"R@{k}"] = round(float(np.mean(r)), 4)
        out[f"Hit@{k}"] = round(float(np.mean(h)), 4)
    rr = []
    for got, rel in zip(ranked_lists, relevant_lists):
        rr.append(next((1 / (i + 1) for i, d in enumerate(got) if d in rel), 0.0))
    out["MRR"] = round(float(np.mean(rr)), 4)
    return out
