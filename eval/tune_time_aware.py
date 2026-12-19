"""Tunes the 4 weights of the time_aware method on the DEV set only (600 questions).
The test sets are never used here, so the test numbers stay fair.

Run:  python eval/tune_time_aware.py
Output: results/time_aware_weights.json
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import load_set, query_vectors
from pipeline.retriever import get_retriever


def mrr_for(feats, rel, r, w):
    rr = []
    for (cand, F), g in zip(feats, rel):
        s = w[0] * F[0] + w[1] * F[1] + w[2] * F[2] + w[3] * F[3]
        seen = []
        for i in cand[np.argsort(-s)]:
            d = r.doc_of[i]
            if d not in seen:
                seen.append(d)
                if d in g:
                    rr.append(1 / len(seen)); break
            if len(seen) == 20:
                rr.append(0); break
        else:
            rr.append(0)
    return float(np.mean(rr))


def main():
    dev = load_set("dev_600.json")
    rel = [q["relevant"] for q in dev]
    out = {}
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=4) if abs(sum(w) - 1) < 1e-6]
    for model in ("minilm", "bge"):
        r = get_retriever(model)
        qv = query_vectors("dev_600.json", model, dev)
        feats = [r.time_aware_scores(q["query"], qv[i:i + 1], "flat") for i, q in enumerate(dev)]
        best = max(grid, key=lambda w: mrr_for(feats, rel, r, w))
        out[model] = dict(zip(["dense", "name", "time", "time_kw"], [round(float(x), 2) for x in best]))
        out[model + "_dev_mrr"] = round(mrr_for(feats, rel, r, best), 4)
        print(model, out[model], out[model + "_dev_mrr"])
    (C.RESULTS / "time_aware_weights.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
